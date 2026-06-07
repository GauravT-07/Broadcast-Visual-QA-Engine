#!/usr/bin/env python3

import cv2
import numpy as np

# Reproducible random frames
rng = np.random.RandomState(42)

# Video settings
fps = 30.0
w, h = 320, 240

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("sample.mp4", fourcc, fps, (w, h))

print("Generating sample.mp4...")

# --------------------------------------------------
# 2 seconds of normal video
# --------------------------------------------------
for _ in range(int(2 * fps)):
    frame = rng.randint(40, 220, (h, w, 3), dtype=np.uint8)
    out.write(frame)

# --------------------------------------------------
# Dark segments with different intensity levels
# --------------------------------------------------
dark_levels = [0, 5, 20, 50, 100]

for level in dark_levels:
    print(f"Adding dark segment with intensity {level}")

    dark_frame = np.full(
        (h, w, 3),
        level,
        dtype=np.uint8
    )

    # 0.5 seconds of this darkness level
    for _ in range(int(0.5 * fps)):
        out.write(dark_frame)

    # 0.5 seconds of normal frames after each segment
    for _ in range(int(0.5 * fps)):
        frame = rng.randint(40, 220, (h, w, 3), dtype=np.uint8)
        out.write(frame)

# --------------------------------------------------
# Freeze section
# --------------------------------------------------
frozen = rng.randint(40, 220, (h, w, 3), dtype=np.uint8)

for _ in range(int(3 * fps)):
    out.write(frozen)

# --------------------------------------------------
# Blurred section
# --------------------------------------------------
blur = np.full((h, w, 3), 120, dtype=np.uint8)
blur = cv2.GaussianBlur(blur, (31, 31), 8)

for _ in range(int(1 * fps)):
    out.write(blur)

# --------------------------------------------------
# Final normal section
# --------------------------------------------------
for _ in range(int(1 * fps)):
    frame = rng.randint(40, 220, (h, w, 3), dtype=np.uint8)
    out.write(frame)

out.release()

print("sample.mp4 created successfully!")