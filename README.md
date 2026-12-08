# Seat Occupancy Tracker — Room Seat Empty-Time Counter

Detect karta hai ke room mein kitne persons hain, kaunsi seat par koi baitha hai,
kaunsi chair **free hai, kitni der se free hai**, aur **last selected time
(har hour: 1h, 2h, 3h ... 10h, phir 12h aur 24h) mein total kitne minutes empty rahi**.

**No training.** Sirf already-trained open-source model use hota hai:
- **YOLOv8s** (Ultralytics, COCO pre-trained) — `person` + `chair` classes built-in
- OpenCV for video, SQLite for time history (built into Python)

## How it works
1. YOLOv8 har frame mein persons detect karta hai.
2. Har seat ek fixed zone (box) hai. Person ka bottom-centre point us zone mein
   ho ya strong overlap ho → seat **OCCUPIED**, warna **FREE**.
3. Har seat ki state-change SQLite mein interval ki tarah save hoti hai
   (vacant start → end). Isi liye program band karke dobara chalaane par bhi
   last 24h ka total sahi rehta hai.
4. **Debounce (2.5 sec):** ek frame mein detection miss ho jaye to timer reset
   nahi hota — state tabhi badalti hai jab 2.5 sec tak lagatar change rahe.

## Setup (one time)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run — 2 tareeqay

### A) Manual seats (fixed camera ke liye best / most accurate)
```bash
python seat_setup.py --source 0     # har seat par 2 corners click karo, phir 's' save
python seat_tracker.py --source 0
```

### B) Auto chairs (quick demo, setup nahi chahiye)
```bash
python seat_tracker.py --source 0 --auto-chairs
# pehle 5 seconds mein YOLO khud chairs detect karke seats bana lega
```

Video / CCTV:
```bash
python seat_tracker.py --source class.mp4 --save
python seat_tracker.py --source "rtsp://user:pass@192.168.1.64:554/stream1"
```

## Live screen par
- Upar HUD: `Persons in room: X | Seats: N | Occupied: .. | Free: ..`
- Green box = OCCUPIED, Red box = `S1 FREE 12m 30s` (kab se empty hai)

## Keys
| Key | Kaam |
|---|---|
| `h` | Report window change: 1h → 2h → 3h → 4h → 5h → 6h → 7h → 8h → 9h → 10h → 12h → 24h |
| `r` | Report print + CSV save |
| `q` | Quit (final report auto-save hota hai) |

## Report example (CSV)
| seat | status_now | current_empty_duration | total_empty_minutes_last_<window>h |
|---|---|---|---|
| S1 | FREE | 12m 30s | 184.5 |
| S2 | OCCUPIED | 0s | 96.0 |

## Files
- `seat_tracker.py` — main program
- `seat_setup.py` — seat boxes draw karne ka tool
- `seats_example.json` — example seat layout (apna `seats.json` setup tool se banao)
- `occupancy.db` — run karne par banta hai (24h+ history)
- `report_*.csv` — har report

## Honest limits
- Camera fixed aur seat visible ho to accuracy best hai. Person seat se utth kar
  peeche khada ho jaye to bhi kuch dair overlap reh sakta hai — is liye seat box
  sirf chair + baithne wali jagah par rakho, poori desk par nahi.
- Bohat zyada bheed / occlusion mein YOLO miss kar sakta hai; `yolov8m.pt`
  (`--model yolov8m.pt`) slower magar zyada accurate hai.
- Peeche se aane wale view (back view) mein bhi chalta hai kyunke hum face nahi,
  poora person detect karte hain.
