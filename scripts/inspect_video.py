import cv2
import glob
import os

video_files = glob.glob("data/raw_videos/*.*")

if not video_files:
    print("No videos found in data/raw_videos/. Copy a clip there first!")
else:
    for path in video_files:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"Error opening {path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0

        print(f"File: {os.path.basename(path)}")
        print(f"  Resolution : {width}x{height}")
        print(f"  FPS        : {fps:.2f}")
        print(f"  Duration   : {duration_sec:.1f} seconds ({total_frames} frames)\n")
        cap.release()