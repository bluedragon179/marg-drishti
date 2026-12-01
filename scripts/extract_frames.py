import cv2
import glob
import os
import numpy as np

# Configuration parameters tuned for 1080p @ 60 FPS
INPUT_DIR = "data/raw_videos/*.*"
OUTPUT_DIR = "data/extracted_frames"
TARGET_FPS = 2.0          # Extract 2 frames per second
BLUR_THRESHOLD = 20.0    # Drop frames with Laplacian variance < 100
MOTION_THRESHOLD = 3.0    # Drop frames if average pixel change < 3.0

os.makedirs(OUTPUT_DIR, exist_ok=True)
video_files = glob.glob(INPUT_DIR)

for video_path in video_files:
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(round(fps / TARGET_FPS)))
    
    frame_idx = 0
    saved_count = 0
    dropped_blur = 0
    dropped_static = 0
    prev_gray = None

    print(f"Processing {video_name} (Sampling 1 every {frame_interval} frames)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Gate 1: Sample at TARGET_FPS
        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Gate 2: Check sharpness via Laplacian variance
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            if blur_score < BLUR_THRESHOLD:
                dropped_blur += 1
                frame_idx += 1
                continue

            # Gate 3: Check vehicle motion via frame differencing
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                motion_score = np.mean(diff)
                if motion_score < MOTION_THRESHOLD:
                    dropped_static += 1
                    frame_idx += 1
                    continue

            # Passed all gates -> Save frame as high-quality JPEG
            out_filename = f"{video_name}_frame_{frame_idx:05d}.jpg"
            out_path = os.path.join(OUTPUT_DIR, out_filename)
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            prev_gray = gray
            saved_count += 1

        frame_idx += 1

    cap.release()
    print(f"Done! Saved: {saved_count} | Dropped (Blurry): {dropped_blur} | Dropped (Static): {dropped_static}")
