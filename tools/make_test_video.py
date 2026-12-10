"""Make a 30-second test video where we know exactly what happens.

  0-8 s   a "room" (fixed camera, slight hand-held wobble, sensor noise); nothing moves
  8-16 s  a person-sized box walks across the room, then stops and stays still
  16-20 s nothing moves (the box is still there: stillness memory should keep it in focus for a bit)
  20 s    scene cut to a different room
  22-27 s a small object (a "dropped item") moves in one corner
  all the time: a ceiling fan spins in the top-left corner (routine motion to ignore)
Usage: python tools/make_test_video.py [output.mp4]
"""
import sys
import cv2
import numpy as np

W, H, FPS, SECONDS = 1280, 720, 25, 30
out = sys.argv[1] if len(sys.argv) > 1 else "test_video.mp4"
rng = np.random.default_rng(1)


def room(seed):
    r = np.random.default_rng(seed)
    img = np.full((H + 40, W + 40, 3), r.integers(60, 120, 3), np.uint8)
    for _ in range(25):  # furniture-ish rectangles
        x, y = int(r.integers(0, W)), int(r.integers(0, H))
        w, h = int(r.integers(40, 300)), int(r.integers(40, 250))
        cv2.rectangle(img, (x, y), (x + w, y + h), tuple(int(c) for c in r.integers(30, 230, 3)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


rooms = [room(1), room(2)]
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(FPS * SECONDS):
    t = i / FPS
    scene = rooms[0] if t < 20 else rooms[1]
    frame = scene.copy()
    if 8 <= t < 20:  # walking "person" that stops at 14 s
        x = int(100 + min(t - 8, 6) * 140)
        cv2.rectangle(frame, (x, 300), (x + 90, 620), (40, 40, 200), -1)
        cv2.circle(frame, (x + 45, 270), 35, (150, 180, 230), -1)
    if 22 <= t < 27:  # small dropped item rolling in a corner
        x = int(1000 + (t - 22) * 30)
        cv2.circle(frame, (x, 650), 18, (20, 220, 240), -1)
    # ceiling fan: constant spinning, carries no new information
    cx, cy = 120, 110
    for k in range(3):
        a = t * 6.0 + k * 2.094
        cv2.line(frame, (cx, cy), (int(cx + 80 * np.cos(a)), int(cy + 80 * np.sin(a))), (235, 235, 235), 12)
    cv2.circle(frame, (cx, cy), 14, (40, 40, 40), -1)
    # hand-held wobble: shift by up to 3 px
    dx, dy = int(3 * np.sin(t * 2.1)) + 20, int(3 * np.cos(t * 1.7)) + 20
    frame = frame[dy:dy + H, dx:dx + W].copy()
    noise = rng.normal(0, 4, frame.shape)
    frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
    writer.write(frame)
writer.release()
print("wrote", out)
