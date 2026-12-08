"""
Seat Occupancy Tracker - Room / Classroom / Library / Waiting Room
====================================================================
Uses ONLY a pre-trained open-source model - no training needed:
  - YOLOv8s (Ultralytics, trained on COCO) -> detects 'person' (0) and 'chair' (56)

What it does:
  1. Counts how many persons are in the room (live).
  2. For every seat/chair, decides: OCCUPIED (a person is sitting) or FREE.
  3. For a FREE seat: how long it has been empty continuously (live timer).
  4. For any selected window in the last 24h:
     1h, 2h, 3h, 4h, 5h, 6h, 7h, 8h, 9h, 10h, 12h, 24h
     total minutes that seat stayed empty - saved in SQLite, so the
     history survives even if you stop and restart the program.

Seat definition (2 modes):
  A) Manual ROIs (RECOMMENDED for a fixed camera): run seat_setup.py once,
     draw a box around each seat, it saves seats.json. Most accurate.
  B) --auto-chairs : YOLO detects chairs itself during the first 5 seconds
     and freezes those boxes as seats. Good for a quick demo.

Run:
  python seat_tracker.py --source 0                 # webcam, manual seats
  python seat_tracker.py --source video.mp4 --save  # video file + save output
  python seat_tracker.py --source 0 --auto-chairs   # no seats.json needed
  python seat_tracker.py --source "rtsp://..."      # CCTV camera

Keys while running:
  q = quit        r = print + save report (CSV) for the selected window
  h = cycle window: 1h -> 2h -> 3h -> 4h -> 5h -> 6h -> 7h -> 8h -> 9h
                    -> 10h -> 12h -> 24h -> back to 1h
"""

# Every-hour windows up to 10h, then 12h and 24h (Abdullah's spec, 2026-12-07)
WINDOWS_HOURS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 24.0]

import argparse
import csv
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PERSON, CHAIR = 0, 56


# ---------------------------------------------------------------- database
class VacancyDB:
    """Stores occupied/vacant intervals per seat, so 24h history is real."""

    def __init__(self, path="occupancy.db"):
        self.db = sqlite3.connect(path)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS intervals(
                   seat_id TEXT, state TEXT, start_ts REAL, end_ts REAL)"""
        )
        self.db.commit()

    def open_interval(self, seat_id, state, ts):
        self.db.execute(
            "INSERT INTO intervals VALUES (?,?,?,NULL)", (seat_id, state, ts)
        )
        self.db.commit()

    def close_and_open(self, seat_id, new_state, ts):
        self.db.execute(
            "UPDATE intervals SET end_ts=? WHERE seat_id=? AND end_ts IS NULL",
            (ts, seat_id),
        )
        self.open_interval(seat_id, new_state, ts)

    def close_all(self, ts):
        self.db.execute("UPDATE intervals SET end_ts=? WHERE end_ts IS NULL", (ts,))
        self.db.commit()

    def total_empty_seconds(self, seat_id, window_hours, now):
        """Total vacant seconds of a seat inside [now-window, now]."""
        start = now - window_hours * 3600
        rows = self.db.execute(
            "SELECT start_ts, end_ts FROM intervals WHERE seat_id=? AND state='vacant'",
            (seat_id,),
        ).fetchall()
        total = 0.0
        for s, e in rows:
            e = now if e is None else e
            total += max(0.0, min(e, now) - max(s, start))
        return total


# ---------------------------------------------------------------- seats
class Seat:
    def __init__(self, seat_id, box):
        self.id = seat_id
        self.box = box  # (x1, y1, x2, y2) in pixels
        self.occupied = None        # None = unknown (first frame)
        self.since = time.time()    # when current state started
        self._candidate = None      # debounce
        self._candidate_since = None

    def update(self, is_occupied, now, db, confirm_seconds=2.5):
        """Debounced state change: a flicker of < confirm_seconds is ignored.
        This is important - one missed detection must NOT reset the timer."""
        if self.occupied is None:
            self.occupied, self.since = is_occupied, now
            db.open_interval(self.id, "occupied" if is_occupied else "vacant", now)
            return
        if is_occupied == self.occupied:
            self._candidate = None
            return
        if self._candidate != is_occupied:
            self._candidate, self._candidate_since = is_occupied, now
        elif now - self._candidate_since >= confirm_seconds:
            self.occupied, self.since = is_occupied, now
            self._candidate = None
            db.close_and_open(self.id, "occupied" if is_occupied else "vacant", now)


def load_manual_seats(path, frame_w, frame_h):
    """seats.json holds NORMALISED boxes (0-1) so it works at any resolution."""
    import json

    data = json.loads(Path(path).read_text())
    seats = []
    for i, b in enumerate(data["seats"]):
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        box = (int(x1 * frame_w), int(y1 * frame_h),
               int(x2 * frame_w), int(y2 * frame_h))
        seats.append(Seat(b.get("id", f"S{i+1}"), box))
    return seats


def person_sits_on(person_box, seat_box):
    """A person is 'sitting on' a seat if their bottom-centre point falls
    inside the (slightly expanded) seat box, OR they overlap it strongly."""
    px1, py1, px2, py2 = person_box
    sx1, sy1, sx2, sy2 = seat_box
    cx, bottom = (px1 + px2) / 2, py2 - 0.10 * (py2 - py1)
    ex, ey = 0.18 * (sx2 - sx1), 0.18 * (sy2 - sy1)  # 18% tolerance margin
    if sx1 - ex <= cx <= sx2 + ex and sy1 - ey <= bottom <= sy2 + ey:
        return True
    ix1, iy1 = max(px1, sx1), max(py1, sy1)
    ix2, iy2 = min(px2, sx2), min(py2, sy2)
    if ix2 > ix1 and iy2 > iy1:
        overlap = (ix2 - ix1) * (iy2 - iy1)
        return overlap / max(1, (px2 - px1) * (py2 - py1)) > 0.25
    return False


def fmt_duration(seconds):
    seconds = int(seconds)
    h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
    return f"{h}h {m:02d}m" if h else (f"{m}m {s:02d}s" if m else f"{s}s")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0=webcam, video path, or RTSP URL")
    ap.add_argument("--model", default="yolov8s.pt", help="pre-trained YOLOv8 weights")
    ap.add_argument("--seats", default="seats.json")
    ap.add_argument("--auto-chairs", action="store_true",
                    help="detect chairs with YOLO instead of using seats.json")
    ap.add_argument("--window", type=float, default=24.0, choices=WINDOWS_HOURS,
                    help="report window in hours: 1-10, 12 or 24 (change live with 'h' key)")
    ap.add_argument("--conf", type=float, default=0.35, help="person confidence")
    ap.add_argument("--chair-conf", type=float, default=0.20,
                    help="chair confidence (lower than person: chairs are harder "
                         "for YOLO to see, especially partly hidden ones)")
    ap.add_argument("--confirm-seconds", type=float, default=2.5,
                    help="state must stay changed this long before the timer switches")
    ap.add_argument("--db", default="occupancy.db")
    ap.add_argument("--save", action="store_true", help="save annotated video")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="detection image size (1280=accurate/GPU, 640=fast/CPU)")
    ap.add_argument("--skip", type=int, default=1,
                    help="run detection every Nth frame and reuse the last result "
                         "in between (seat occupancy changes slowly, so 3 is safe)")
    ap.add_argument("--cpu-lite", action="store_true",
                    help="no-GPU preset: yolov8n + imgsz 640 + detect every 3rd frame")
    args = ap.parse_args()
    if args.cpu_lite:
        if args.model == "yolov8s.pt":
            args.model = "yolov8n.pt"
        args.imgsz, args.skip = 640, 3
        print("CPU-lite mode: yolov8n, imgsz=640, detection every 3rd frame - no GPU needed.")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not read the first frame.")
    H, W = frame.shape[:2]

    model = YOLO(args.model)  # pre-trained on COCO - downloads automatically once
    db = VacancyDB(args.db)

    # ---- seats ------------------------------------------------------
    seats, chair_samples = [], []
    if not args.auto_chairs:
        if not Path(args.seats).exists():
            raise SystemExit(
                f"{args.seats} not found. Either run seat_setup.py first "
                f"to draw your seats, or use --auto-chairs."
            )
        seats = load_manual_seats(args.seats, W, H)
        print(f"Loaded {len(seats)} seats from {args.seats}")
    else:
        print("Auto-chair mode: collecting chairs for 5 seconds, keep camera still...")

    writer = None
    if args.save:
        writer = cv2.VideoWriter("output_seats.mp4",
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 cap.get(cv2.CAP_PROP_FPS) or 20, (W, H))

    windows = WINDOWS_HOURS
    window = args.window
    started = time.time()

    def report(now):
        rows = []
        for s in seats:
            empty_min = db.total_empty_seconds(s.id, window, now) / 60
            cur = 0.0 if s.occupied else now - s.since
            rows.append([s.id, "OCCUPIED" if s.occupied else "FREE",
                         fmt_duration(cur), f"{empty_min:.1f}"])
        name = f"report_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seat", "status_now", "current_empty_duration",
                        f"total_empty_minutes_last_{window:g}h"])
            w.writerows(rows)
        print(f"\n--- Report (last {window:g}h) -> {name} ---")
        for r in rows:
            print(f"  {r[0]:>4}  {r[1]:<9} empty now: {r[2]:>9}   "
                  f"total empty: {r[3]} min")
        return name

    frame_idx, persons, chairs, chair_confs = 0, [], [], []
    try:
        while True:
            if frame is None:
                ok, frame = cap.read()
                if not ok:
                    break
            now = time.time()
            frame_idx += 1

            if frame_idx % max(1, args.skip) == 0 or not persons:
                # One pass at the LOWER (chair) threshold, then filter per class:
                # a chair at 25% confidence is real, a person at 25% often is not.
                result = model.predict(frame, classes=[PERSON, CHAIR],
                                       conf=min(args.conf, args.chair_conf),
                                       imgsz=args.imgsz, verbose=False)[0]
                persons, chairs, chair_confs = [], [], []
                for box, cls, cf in zip(result.boxes.xyxy.cpu().numpy(),
                                        result.boxes.cls.cpu().numpy(),
                                        result.boxes.conf.cpu().numpy()):
                    if int(cls) == PERSON and cf >= args.conf:
                        persons.append(box)
                    elif int(cls) == CHAIR and cf >= args.chair_conf:
                        chairs.append(box)
                        chair_confs.append(float(cf))

            # ---- auto-chair calibration (first 5 seconds) -----------
            if args.auto_chairs and not seats:
                chair_samples.extend(chairs)
                if now - started >= 5:
                    # cluster sampled chair boxes by centre proximity
                    clusters = []
                    for b in chair_samples:
                        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                        hit = next((k for k in clusters
                                    if abs(k[0][0] - c[0]) < 60 and abs(k[0][1] - c[1]) < 60),
                                   None)
                        if hit:
                            hit[1].append(b)
                        else:
                            clusters.append((c, [b]))
                    for i, (_, bs) in enumerate(clusters):
                        if len(bs) >= 3:  # seen repeatedly = a real chair
                            seats.append(Seat(f"S{i+1}", tuple(np.median(bs, axis=0).astype(int))))
                    print(f"Auto-detected {len(seats)} chairs as seats.")
                    if not seats:
                        raise SystemExit("No chairs detected. Use manual mode (seat_setup.py).")
                frame = None
                continue

            # ---- occupancy per seat ---------------------------------
            for s in seats:
                s.update(any(person_sits_on(p, s.box) for p in persons),
                         now, db, args.confirm_seconds)

            # ---- draw ------------------------------------------------
            for b, cf in zip(chairs, chair_confs):  # detected chairs, purple
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(frame, f"chair {cf:.0%}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
            for p in persons:
                x1, y1, x2, y2 = map(int, p)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
            free = 0
            for s in seats:
                x1, y1, x2, y2 = s.box
                if s.occupied:
                    label, colour = f"{s.id} OCCUPIED", (0, 200, 0)
                else:
                    free += 1
                    label = f"{s.id} FREE {fmt_duration(now - s.since)}"
                    colour = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

            hud = (f"Persons in room: {len(persons)} | Seats: {len(seats)} | "
                   f"Occupied: {len(seats)-free} | Free: {free} | "
                   f"Window: last {window:g}h  [h]=change  [r]=report  [q]=quit")
            cv2.rectangle(frame, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1)

            if writer:
                writer.write(frame)
            cv2.imshow("Seat Occupancy Tracker", frame)
            frame = None

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                report(time.time())
            elif key == ord("h"):
                window = windows[(windows.index(window) + 1) % len(windows)]
                print(f"Report window -> last {window:g}h")
    finally:
        db.close_all(time.time())
        report(time.time())
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
