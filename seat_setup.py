"""
Seat Setup Tool - run ONCE for a fixed camera.
Click two corners (top-left, then bottom-right) around each seat/chair.
Keys:  n = nothing (just click next seat)   u = undo last   s = save & quit   q = quit without saving
Saves seats.json with NORMALISED coordinates (works at any resolution).

  python seat_setup.py --source 0
  python seat_setup.py --source video.mp4
"""
import argparse
import json

import cv2

clicks, seats = [], []


def on_mouse(event, x, y, flags, frame_shape):
    global clicks
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x / frame_shape[1], y / frame_shape[0]))
        if len(clicks) == 2:
            (ax, ay), (bx, by) = clicks
            seats.append({
                "id": f"S{len(seats)+1}",
                "x1": min(ax, bx), "y1": min(ay, by),
                "x2": max(ax, bx), "y2": max(ay, by),
            })
            clicks = []
            print(f"Seat S{len(seats)} added. Total: {len(seats)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--out", default="seats.json")
    args = ap.parse_args()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read a frame from {args.source}")

    cv2.namedWindow("Seat Setup")
    cv2.setMouseCallback("Seat Setup", on_mouse, frame.shape)
    while True:
        view = frame.copy()
        H, W = frame.shape[:2]
        for s in seats:
            cv2.rectangle(view, (int(s["x1"]*W), int(s["y1"]*H)),
                          (int(s["x2"]*W), int(s["y2"]*H)), (0, 200, 0), 2)
            cv2.putText(view, s["id"], (int(s["x1"]*W), int(s["y1"]*H) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        cv2.putText(view, f"Seats: {len(seats)}  click 2 corners per seat | u=undo s=save q=quit",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Seat Setup", view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and seats:
            seats.pop()
        elif key == ord("s"):
            with open(args.out, "w") as f:
                json.dump({"seats": seats}, f, indent=2)
            print(f"Saved {len(seats)} seats -> {args.out}")
            break
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
