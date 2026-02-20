import cv2
import numpy as np
import time
import csv
import os
from datetime import datetime

# ✅ Put your video name here
VIDEO_PATH = r"C:\Users\prath\OneDrive\Desktop\smart-parking-dashboard\sample.mp4"          # keep video in same folder OR use full path
CSV_FILE = "traffic_obstacle_log.csv"

STATIONARY_SECONDS = 20
MIN_AREA = 800

def main():
    print("✅ Script started")
    print("📁 Working folder:", os.getcwd())
    print("🎥 Trying to open video:", VIDEO_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)

    # ✅ If video not opening, print exact reason
    if not cap.isOpened():
        print("❌ ERROR: Video could NOT be opened.")
        print("✅ Fix:")
        print("   1) Put sample.mp4 in the SAME folder as this .py file")
        print("   2) OR set full path like:")
        print(r"      VIDEO_PATH = r'C:\Users\prath\OneDrive\Desktop\smart-parking-dashboard\sample.mp4'")
        input("Press ENTER to exit...")
        return

    # Try reading first frame (important)
    ok, frame = cap.read()
    if not ok or frame is None:
        print("❌ ERROR: Video opened but first frame could NOT be read.")
        print("✅ Fix: video may be corrupted or unsupported format.")
        input("Press ENTER to exit...")
        return

    # Reset to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("✅ Video opened successfully. Starting LIVE window...")
    fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=36, detectShadows=True)

    tracks = {}
    next_id = 1

    # CSV setup
    file_exists = os.path.isfile(CSV_FILE)
    csv_fp = open(CSV_FILE, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_fp)
    if not file_exists:
        writer.writerow(["timestamp", "id", "x", "y", "stationary_seconds", "status"])

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✅ Video ended.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fg = fgbg.apply(gray)

            fg = cv2.medianBlur(fg, 5)
            fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]

            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            detections = []
            for c in contours:
                area = cv2.contourArea(c)
                if area < MIN_AREA:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                cx = x + w // 2
                cy = y + h // 2
                detections.append((cx, cy))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

            now = time.time()

            # simple matching
            updated = set()
            for (cx, cy) in detections:
                best_id = None
                best_d = 10**18

                for tid, tr in tracks.items():
                    px, py, start_t, last_seen = tr
                    d = (cx - px) ** 2 + (cy - py) ** 2
                    if d < best_d:
                        best_d = d
                        best_id = tid

                if best_id is not None and best_d < 4000:   # ~63px
                    px, py, start_t, _ = tracks[best_id]
                    tracks[best_id] = (cx, cy, start_t, now)
                    updated.add(best_id)
                else:
                    tracks[next_id] = (cx, cy, now, now)
                    updated.add(next_id)
                    next_id += 1

            # remove old tracks
            for tid in list(tracks.keys()):
                px, py, start_t, last_seen = tracks[tid]
                if now - last_seen > 2.5:
                    del tracks[tid]

            # draw + log
            for tid, (cx, cy, start_t, last_seen) in tracks.items():
                stationary = int(now - start_t)

                status = "MOVING"
                if stationary > 2:
                    status = "STATIONARY"
                if stationary >= STATIONARY_SECONDS:
                    status = "OBSTACLE"

                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                cv2.putText(frame, f"ID:{tid} {status}",
                            (cx + 8, cy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    tid, cx, cy, stationary, status
                ])

            cv2.imshow("Vendor Detection LIVE (press Q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("✅ Quit pressed.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        csv_fp.close()
        print("✅ CSV saved:", CSV_FILE)
        input("Press ENTER to close...")

if __name__ == "__main__":
    main()