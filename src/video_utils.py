from pathlib import Path


import cv2
import numpy as np
from PIL import Image


def sample_frames_from_video(video_path, max_frames=8, target_size=(224, 224)):
    """Uniformly sample frames from a local video file and return them as PIL images."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    sample_count = min(max_frames, total_frames)
    frame_indices = np.linspace(0, total_frames - 1, num=sample_count, dtype=int)
    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame).resize(target_size)
        frames.append(pil_image)

    cap.release()
    return frames
