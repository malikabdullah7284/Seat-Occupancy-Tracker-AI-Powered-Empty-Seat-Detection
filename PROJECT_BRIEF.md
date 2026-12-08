# Seat Occupancy Tracker — Full Project Brief

## 1. Introduction — ye project hai kya?

Ek computer-vision system jo ek fixed camera se room ko dekhta hai aur batata hai:

- Room mein is waqt **kitne persons** hain
- Kaunsi seat/chair par koi **baitha hai (OCCUPIED)** aur kaunsi **free hai (FREE)**
- Free seat **kab se** empty hai (live timer, e.g. `S3 FREE 12m 30s`)
- Kisi bhi selected time frame mein woh seat **total kitne minutes** empty rahi —
  time frames: **har hour 1h, 2h, 3h … 10h, phir 12h, phir 24h**

Use cases: classroom / lecture hall, library study seats, computer lab,
office workstations, hospital waiting area, cafe/restaurant tables.
Manager ko pata chalta hai kaunsi seats waste ho rahi hain, peak hours kya hain,
aur space ka actual use kitna hai.

**Sab se important baat: hum koi model train NAHI kar rahe.**
Ek already-trained, open-source model (YOLOv8, COCO dataset par pre-trained)
use hota hai, jisme `person` aur `chair` classes pehle se mojood hain.

---

## 2. How it can be made — banaya kaise ja sakta hai?

### Option jo hum ne choose kiya (aur kyun)
| Sawal | Faisla | Wajah |
|---|---|---|
| Model train karein ya ready-made? | **Ready-made YOLOv8 (pre-trained)** | Training ke liye hazaron labelled photos + GPU + haftay chahiye. Pre-trained model day-1 se behtar hai. |
| Seat occupied kaise pata chale? | **Seat zones + person overlap** | Har seat ek fixed box (zone) hai. Person ka sitting point us zone mein = occupied. Simple, fast, explainable. |
| Empty time kaise count ho? | **SQLite mein intervals** | Har state-change (occupied→vacant) time ke sath save. Phir kisi bhi window (1–24h) ka total = intervals ka overlap jod kar. |
| Galat flicker se kaise bachein? | **2.5 sec debounce** | Ek frame miss honay se timer reset nahi hota. |

### Dusre mumkin tareeqay (jo hum ne nahi liye)
- **Pose estimation** (keypoints se "baitha hua" posture check karna) — zyada
  accurate magar slow aur complex; v2 mein add ho sakta hai.
- **Har chair par sensor** (pressure/IR) — hardware cost har seat par, camera
  wala tareeqa ek hi camera se poora room cover karta hai.
- **Apna custom model train karna** — sirf tab jab koi bohat special seat/
  environment ho jahan pre-trained model fail ho. Abhi zaroorat nahi.

---

## 3. How it WILL be made — system kaise kaam karega (pipeline)

```
Camera (webcam / video / CCTV RTSP)
        │  frames (OpenCV)
        ▼
YOLOv8s / YOLOv8n  (pre-trained, COCO)   → persons + chairs ke boxes
        │
        ▼
Seat Mapping ── har person ko seats se match karo
        │        (bottom-centre point seat zone mein? ya overlap > 25%?)
        ▼
State Machine ─ har seat: OCCUPIED / FREE  (2.5s debounce ke sath)
        │
        ▼
SQLite Database ─ har interval save: seat, state, start_time, end_time
        │
        ▼
Report Engine ─ selected window (1–10h, 12h, 24h) mein
        │         total empty minutes = vacant intervals ka overlap
        ▼
Output: Live screen (boxes + timers + counts)  +  CSV report
```

### Har hisse ki implementation
1. **Video input (OpenCV):** `cv2.VideoCapture` — source `0` = webcam,
   file path = video, RTSP URL = CCTV/DVR camera.
2. **Detection (Ultralytics YOLOv8):** `model.predict(frame, classes=[0, 56])`
   sirf person aur chair detect karta hai — baqi 78 COCO classes ignore,
   is se speed bhi barhti hai.
3. **Seats define karna (2 modes):**
   - *Manual (recommended):* `seat_setup.py` se har seat par ek box draw karo,
     `seats.json` mein normalised (0–1) coordinates save hotay hain.
   - *Auto:* `--auto-chairs` — pehle 5 seconds mein YOLO khud chairs detect
     karke unhein seats bana leta hai.
4. **Sitting logic:** person ke box ka bottom-centre point (jahan banda baithta
   hai) seat zone ke andar (18% margin ke sath) ho, ya person-seat overlap
   person ke area ka 25% se zyada ho → seat occupied.
5. **Timing / database:** seat ki state badalte hi purana interval band,
   naya shuru (SQLite table `intervals`). Isi liye program restart honay
   par bhi last 24h ka record mehfooz rehta hai.
6. **Window calculation:** report ke waqt `[now − window, now]` se tamam
   vacant intervals ka overlap jod kar total empty minutes nikalte hain.
   Ye logic unit-test se verify shuda hai (1h→60, 5h→300 min waghera PASS).
7. **Display & report:** green box = occupied, red box = free + live timer,
   upar HUD mein persons/seats/free count, `r` key se CSV report,
   `h` key se window change (1→2→…→10→12→24h).

---

## 4. Implementation plan — steps (kya ho chuka, kya baqi hai)

| Phase | Kaam | Status |
|---|---|---|
| 1 | Core tracker: detection + seat logic + timers | ✅ Done |
| 2 | SQLite 24h history + CSV reports + hourly windows (1–10, 12, 24) | ✅ Done |
| 3 | Seat setup tool + auto-chair mode | ✅ Done |
| 4 | CPU-lite mode (bina GPU ke liye) | ✅ Done |
| 5 | Apni webcam/video par pehla live test + seat boxes set karna | ⏳ Next — tumhare laptop par |
| 6 | Accuracy test: manual count se compare (kitni seats sahi detect huin) | ⏳ Test ke baad |
| 7 | (Optional v2) Dashboard/website par reports, multi-camera, pose check | 🔜 Baad mein |

**Chalana:**
```bash
pip install -r requirements.txt
python seat_setup.py --source 0                      # seats draw karo (ek dafa)
python seat_tracker.py --source 0                    # normal mode
python seat_tracker.py --source 0 --cpu-lite         # bina GPU ke liye
python seat_tracker.py --source class.mp4 --window 5 --save   # video, last 5h report
```

**Tech stack:** Python, Ultralytics YOLOv8 (open-source, pre-trained),
OpenCV, SQLite (Python built-in), NumPy. Koi paid cheez nahi.

---

## 5. Kya ye bina GPU ke ban / chal sakta hai? — YES ✅

**Short answer: haan, 100%. GPU lazmi nahi hai.**

Samjho kyun:
- GPU ki asal zaroorat **training** mein hoti hai. Hum training kar hi nahi
  rahe — model pehle se trained hai. Hum sirf **inference** (chalana) kar
  rahe hain, jo CPU par bhi hota hai.
- Seat occupancy slow-change cheez hai: banda seat par minutes baithta hai,
  milliseconds mein nahi. Humein 30 FPS ki zaroorat hi nahi — **2–5 FPS
  detection bhi kaafi** hai. Yahi hamari sab se bari sahulat hai.

### CPU par speed bachane ke 3 tareeqay (code mein shamil)
1. **`--cpu-lite` mode:** chhota model `yolov8n` (nano) + image size 640.
2. **Frame skipping:** har 3rd frame par detection, beech walay frames mein
   purana result — timer phir bhi har second sahi chalta hai kyunke woh
   wall-clock time se hai, frames se nahi.
3. **Sirf 2 classes:** person + chair — baqi classes off.

### Realistic expectations (andaazan)
| Setup | Expected speed | Kaafi hai? |
|---|---|---|
| Normal laptop CPU (i5/i7) + `yolov8s` @1280 (default) | ~2–5 FPS | Haan, magar slow feel ho sakta hai |
| Normal laptop CPU + `--cpu-lite` (yolov8n @640, skip 3) | ~8–15 FPS effective | ✅ Bilkul kaafi |
| Koi bhi GPU (GTX 1650 bhi) + yolov8s @1280 | 25–30+ FPS | Smooth real-time |

### GPU kab chahiye hoga?
- Ek sath **bohat si cameras** (4–8+) chalani hon
- Har frame par full 30 FPS real-time chahiye ho
- Kal ko apna **custom model train** karna par jaye

**Natija:** tumhare maujooda laptop par, bina GPU khareeday, ye project
banega bhi aur chalega bhi. GPU sirf speed/scale ka bonus hai, shart nahi.
