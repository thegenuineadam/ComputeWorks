"""Make a 30-second fake UI-test screen recording where we know exactly what happens.

  0-2 s   login page, nothing happens
  2-4 s   cursor moves to the email field
  4-7 s   an email address is typed
  7-8 s   cursor moves to the password field; 8-10 s password dots typed
  10-11 s cursor moves to "Sign in"; 11.5 s button pressed
  11.5-14 s loading spinner
  14 s    page changes to a dashboard (whole screen changes)
  14-30 s a clock ticks every second; a "LIVE" banner pulses all the time (routine motion);
          a notification badge appears at 20 s; a chart animates 22-24 s;
          a green "Test passed" message appears at 26 s
Usage: python tools/make_test_screen.py [output.mp4]
"""
import sys

import cv2
import numpy as np

W, H, FPS, SECONDS = 1280, 720, 25, 30
out = sys.argv[1] if len(sys.argv) > 1 else "test_screen.mp4"
FONT = cv2.FONT_HERSHEY_SIMPLEX
EMAIL, PASSWORD = "test.user@example.com", "********"


def text(img, s, x, y, scale=0.7, colour=(40, 40, 40), thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, colour, thick, cv2.LINE_AA)


def chrome(img, url):
    cv2.rectangle(img, (0, 0), (W, 50), (225, 225, 225), -1)
    cv2.rectangle(img, (120, 10), (W - 120, 40), (255, 255, 255), -1)
    text(img, url, 135, 32, 0.6, (90, 90, 90))
    for i, c in enumerate([(80, 80, 230), (60, 190, 240), (90, 200, 90)]):
        cv2.circle(img, (25 + i * 25, 25), 8, c, -1)


def cursor(img, x, y):
    pts = np.array([[x, y], [x, y + 22], [x + 6, y + 17], [x + 11, y + 27], [x + 15, y + 25], [x + 10, y + 15], [x + 17, y + 15]])
    cv2.fillPoly(img, [pts], (20, 20, 20))
    cv2.polylines(img, [pts], True, (255, 255, 255), 1)


def lerp(a, b, f):
    f = min(max(f, 0), 1)
    return int(a[0] + (b[0] - a[0]) * f), int(a[1] + (b[1] - a[1]) * f)


EMAIL_BOX, PASS_BOX, BUTTON = (440, 300, 400, 44), (440, 380, 400, 44), (440, 460, 400, 50)
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(FPS * SECONDS):
    t = i / FPS
    img = np.full((H, W, 3), 248, np.uint8)
    if t < 14:
        chrome(img, "https://shop.example.com/login")
        cv2.rectangle(img, (400, 200), (880, 560), (255, 255, 255), -1)
        cv2.rectangle(img, (400, 200), (880, 560), (210, 210, 210), 1)
        text(img, "Sign in to your account", 470, 250, 0.9, (30, 30, 30), 2)
        for (x, y, w, h), label in [(EMAIL_BOX, "Email"), (PASS_BOX, "Password")]:
            text(img, label, x, y - 8, 0.5, (100, 100, 100))
            cv2.rectangle(img, (x, y), (x + w, y + h), (180, 180, 180), 1)
        typed = EMAIL[:int(max(0, t - 4) / 3 * len(EMAIL))] if t >= 4 else ""
        dots = PASSWORD[:int(max(0, t - 8) / 2 * len(PASSWORD))] if t >= 8 else ""
        text(img, typed, EMAIL_BOX[0] + 10, EMAIL_BOX[1] + 29)
        text(img, dots, PASS_BOX[0] + 10, PASS_BOX[1] + 31)
        pressed = t >= 11.5
        x, y, w, h = BUTTON
        cv2.rectangle(img, (x, y), (x + w, y + h), (150, 90, 20) if pressed else (210, 130, 40), -1)
        text(img, "Signing in..." if pressed else "Sign in", x + 150, y + 33, 0.8, (255, 255, 255), 2)
        if pressed:  # loading spinner
            a = t * 8
            for k in range(8):
                ang = a + k * np.pi / 4
                c = int(80 + 20 * k)
                cv2.circle(img, (int(640 + 26 * np.cos(ang)), int(620 + 26 * np.sin(ang))), 5, (c, c, c), -1)
        # cursor path
        if t < 2:
            cx, cy = 200, 650
        elif t < 4:
            cx, cy = lerp((200, 650), (600, 320), (t - 2) / 2)
        elif t < 7:
            cx, cy = 600, 320
        elif t < 8:
            cx, cy = lerp((600, 320), (600, 400), t - 7)
        elif t < 10:
            cx, cy = 600, 400
        elif t < 11:
            cx, cy = lerp((600, 400), (640, 485), t - 10)
        else:
            cx, cy = 640, 485
        cursor(img, cx, cy)
    else:
        chrome(img, "https://shop.example.com/dashboard")
        cv2.rectangle(img, (0, 50), (220, H), (40, 45, 60), -1)
        for k, item in enumerate(["Overview", "Orders", "Customers", "Reports", "Settings"]):
            text(img, item, 30, 110 + k * 50, 0.65, (220, 220, 230))
        text(img, "Welcome back, Test User", 260, 110, 1.0, (30, 30, 30), 2)
        secs = int(t)  # ticking clock
        text(img, f"10:42:{secs:02d}", W - 170, 100, 0.8, (60, 60, 60), 2)
        # pulsing LIVE banner: moves all the time, means nothing new
        pulse = int(127 + 127 * np.sin(t * 6))
        cv2.rectangle(img, (260, 640), (560, 690), (60, 60, 200 + pulse // 5), -1)
        cv2.circle(img, (290, 665), 10, (pulse, pulse, 255), -1)
        text(img, "LIVE sales feed", 315, 674, 0.7, (255, 255, 255), 2)
        for k in range(3):  # stat cards
            x = 260 + k * 320
            cv2.rectangle(img, (x, 150), (x + 290, 280), (255, 255, 255), -1)
            text(img, ["Orders today", "Revenue", "New customers"][k], x + 20, 190, 0.6, (110, 110, 110))
            text(img, ["128", "$9,412", "37"][k], x + 20, 250, 1.3, (30, 30, 30), 3)
        if t >= 20:  # notification badge
            cv2.circle(img, (W - 210, 90), 14, (50, 50, 220), -1)
            text(img, "3", W - 216, 97, 0.6, (255, 255, 255), 2)
        # chart, animated 22-24 s
        grow = min(max((t - 22) / 2, 0), 1)
        cv2.rectangle(img, (260, 310), (1200, 610), (255, 255, 255), -1)
        for k, v in enumerate([0.4, 0.7, 0.55, 0.9, 0.65, 0.8, 0.5, 0.75]):
            hgt = int(250 * v * (0.3 + 0.7 * grow))
            cv2.rectangle(img, (300 + k * 110, 590 - hgt), (370 + k * 110, 590), (200, 140, 60), -1)
        if t >= 26:  # test result toast
            cv2.rectangle(img, (W - 360, H - 90), (W - 30, H - 30), (90, 170, 60), -1)
            text(img, "Test passed: login works", W - 345, H - 52, 0.65, (255, 255, 255), 2)
    writer.write(img)
writer.release()
print("wrote", out)
