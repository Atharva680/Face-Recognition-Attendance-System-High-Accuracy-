# 🧠 Face Recognition Attendance System (High Accuracy)

A **high-accuracy, offline face recognition attendance system** built with Python, OpenCV, dlib, and `face_recognition`.
The system identifies employees from captured images, marks attendance automatically, and exports results to CSV.

> Designed for **accuracy, robustness, and real-world reliability**.

---

## 🚀 Features

* 🎯 High-accuracy face matching using **128-D facial encodings**
* ⚡ Fast batch processing
* 🧹 Blur detection to avoid false matches
* 👥 Supports multiple reference images per employee
* 📸 Crops and stores matched faces
* 📊 Generates structured `attendance.csv`
* 🧾 Detailed logging for debugging and audits
* 🛡️ Handles corrupt / incompatible images safely

---

## 🗂️ Project Structure

```
FINAL/
│
├── employee_photos/        # Captured images for attendance
├── reference faces/        # Employee reference images
├── matched_faces/          # Cropped matched faces
├── attendance.csv          # Output attendance file
├── debug_log.txt           # Logs
│
├── mark_attendance_final.py
├── requirements.txt
└── README.md
```

---

## 🧠 How It Works

1. **Load Reference Faces**

   * Reads employee images from `reference faces/`
   * Filters blurry images
   * Generates multiple encodings per employee

2. **Process Captured Images**

   * Reads images from `employee_photos/`
   * Detects and encodes faces

3. **Face Matching**

   * Uses Euclidean distance
   * Configurable match threshold
   * Marks attendance on first successful match

4. **Attendance Export**

   * Saves results to `attendance.csv`
   * Status: `Present` / `Absent`

---

## 📊 Output Format

```csv
employee_id,date,time,status
EMP001,2026-02-10,09:42:11,Present
EMP002,2026-02-10,,Absent
```

---

## ⚙️ Configuration

Inside `mark_attendance_final.py`:

```python
MATCH_THRESHOLD = 0.5
BLUR_THRESHOLD = 100.0
NUM_JITTERS = 10
SAVE_MATCHED_FACES = True
```

| Parameter            | Description                |
| -------------------- | -------------------------- |
| `MATCH_THRESHOLD`    | Lower = stricter matching  |
| `BLUR_THRESHOLD`     | Filters low-quality images |
| `NUM_JITTERS`        | Higher = better accuracy   |
| `SAVE_MATCHED_FACES` | Stores cropped matches     |

---

## 📦 Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/face-recognition-attendance.git
cd face-recognition-attendance
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Python 3.8–3.10 recommended** (for dlib compatibility)

---

## ▶️ Usage

1. Add reference images

   ```
   reference faces/EMP001.jpg
   reference faces/EMP002.png
   ```

2. Add captured images

   ```
   employee_photos/cam_001.jpg
   employee_photos/cam_002.jpg
   ```

3. Run the system

   ```bash
   python mark_attendance_final.py
   ```

4. Results generated:

   * `attendance.csv`
   * `matched_faces/`
   * `debug_log.txt`

---

## 🛡️ Accuracy & Reliability

* Laplacian-based blur detection
* dlib-compatible image enforcement
* Distance-based matching (not boolean)
* Robust error handling & logging
* Multiple encodings per employee

---

## 💼 Use Cases

* Corporate attendance systems
* Event & conference check-in
* Secure access verification
* Classroom / lab attendance
* Offline attendance from CCTV snapshots

---

## 🔮 Future Enhancements

* 🎥 Live camera attendance
* 🌐 Web dashboard (Flask / FastAPI)
* 📊 Excel (.xlsx) export
* 🧑‍💼 Employee metadata mapping
* ☁️ Cloud / database integration

---

## 👨‍💻 Author

**Atharva Shinde**
AI / Computer Vision Developer
Focused on **production-ready, high-accuracy systems**

-
