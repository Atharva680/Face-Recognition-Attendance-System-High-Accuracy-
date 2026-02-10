import os
import cv2
import csv
import face_recognition
import numpy as np
from datetime import datetime
from tqdm import tqdm
import logging
from time import time as get_time
from PIL import Image
import io

# ===================== CONFIG =====================
BASE_DIR = r"C:\Users\Helpdesk\Desktop\FINAL"
CAPTURED_DIR = os.path.join(BASE_DIR, "employee_photos")
REFERENCE_DIR = os.path.join(BASE_DIR, "reference faces")
ATTENDANCE_CSV = os.path.join(BASE_DIR, "attendance.csv")
MATCHED_DIR = os.path.join(BASE_DIR, "matched_faces")

MATCH_THRESHOLD = 0.5
BLUR_THRESHOLD = 100.0
NUM_JITTERS = 10
SAVE_MATCHED_FACES = True
# =================================================

os.makedirs(MATCHED_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(BASE_DIR, "debug_log.txt"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s"
)

# =================================================
# 🔥 CRITICAL FIX — dlib compatible image
# =================================================
def force_dlib_compatible(image):
    if image is None:
        return None

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    if len(image.shape) == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    if len(image.shape) != 3 or image.shape[2] != 3:
        return None

    return image


# =================================================
def load_image_robust(path):
    try:
        with open(path, "rb") as f:
            data = f.read()

        pil_img = Image.open(io.BytesIO(data))
        pil_img = pil_img.convert("RGB")
        img = np.array(pil_img)

        return force_dlib_compatible(img)
    except Exception:
        return None


# =================================================
def is_image_blurry(image, threshold=BLUR_THRESHOLD):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold
    except Exception:
        return False


# =================================================
def format_time(seconds):
    if seconds < 60:
        return f"{int(seconds)}s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m" if h else f"{m}m {s}s"


# =================================================
def load_employee_db():
    print("📥 Loading employee reference faces...")
    db = {}
    start = get_time()

    files = [
        f for f in os.listdir(REFERENCE_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for file in tqdm(files, desc="Processing reference faces", unit="file"):
        emp_id = os.path.splitext(file)[0]
        path = os.path.join(REFERENCE_DIR, file)

        image = load_image_robust(path)
        if image is None:
            continue

        if is_image_blurry(image):
            continue

        try:
            locations = face_recognition.face_locations(image, model="hog")
            if not locations:
                continue

            encs = face_recognition.face_encodings(
                image,
                locations,
                num_jitters=NUM_JITTERS,
                model="large"
            )

            if encs:
                db.setdefault(emp_id, []).extend(encs)

        except Exception as e:
            logging.warning("Skipping %s: %s", file, e)

    if not db:
        raise RuntimeError("❌ No employee reference faces loaded")

    print(f"✅ Loaded {len(db)} employees ({format_time(get_time()-start)})")
    return db


# =================================================
employee_db = load_employee_db()

flat_encodings = []
flat_ids = []

for emp, encs in employee_db.items():
    for e in encs:
        flat_encodings.append(e)
        flat_ids.append(emp)

present = set()
first_seen = {}

print("\n🎯 Marking attendance...")
start_att = get_time()

captured = [
    f for f in os.listdir(CAPTURED_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

for img_name in tqdm(captured, desc="Processing captured faces", unit="file"):
    path = os.path.join(CAPTURED_DIR, img_name)
    image = load_image_robust(path)
    if image is None or is_image_blurry(image):
        continue

    locations = face_recognition.face_locations(image, model="hog")
    encs = face_recognition.face_encodings(
        image,
        locations,
        num_jitters=NUM_JITTERS,
        model="large"
    )

    for i, enc in enumerate(encs):
        dists = face_recognition.face_distance(flat_encodings, enc)
        idx = np.argmin(dists)
        dist = dists[idx]

        if dist < MATCH_THRESHOLD:
            emp = flat_ids[idx]
            present.add(emp)
            first_seen.setdefault(emp, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

            if SAVE_MATCHED_FACES:
                top, right, bottom, left = locations[i]
                crop = image[top:bottom, left:right]
                if crop.size:
                    cv2.imwrite(
                        os.path.join(MATCHED_DIR, f"{emp}_{img_name}"),
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                    )

print(f"\n✅ Attendance completed ({format_time(get_time()-start_att)})")

# =================================================
print("\n💾 Saving attendance...")
today = datetime.now().strftime("%Y-%m-%d")

with open(ATTENDANCE_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["employee_id", "date", "time", "status"])

    for emp in sorted(employee_db.keys()):
        if emp in present:
            dt = first_seen[emp].split()
            writer.writerow([emp, dt[0], dt[1], "Present"])
        else:
            writer.writerow([emp, today, "", "Absent"])

print("✅ attendance.csv saved")
print("🎉 SYSTEM WORKING PERFECTLY")
print("=" * 60)
