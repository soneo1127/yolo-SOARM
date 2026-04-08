#!/usr/bin/env python3
"""
丸検出テスト - カメラ映像をリアルタイムで表示し、円を検出したら緑で囲む
'q'で終了、's'でスクリーンショット保存
"""
import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("丸検出テスト - 丸いものをカメラに見せてください")
print("  緑 = 検出OK, 赤 = 真円度不足")
print("  'q' 終了 / 's' スクリーンショット保存")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
        param1=150, param2=60, minRadius=40, maxRadius=180,
    )

    found = False
    if circles is not None:
        for c in np.round(circles[0]).astype(int):
            cx, cy, radius = c
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, (cx, cy), radius + 10, 255, -1)
            cv2.circle(mask, (cx, cy), max(radius - 10, 0), 0, -1)
            ring = cv2.bitwise_and(gray, gray, mask=mask)
            edges = cv2.Canny(ring, 80, 200)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            passed = circularity >= 0.6 and radius >= 40
            color = (0, 255, 0) if passed else (0, 0, 255)
            cv2.circle(display, (cx, cy), radius, color, 2)
            cv2.circle(display, (cx, cy), 3, color, -1)
            cv2.putText(display, f"r={radius} c={circularity:.2f} {'OK' if passed else 'NG'}",
                        (cx - 60, cy - radius - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if passed:
                found = True

    status = "CIRCLE DETECTED!" if found else "No circle"
    color = (0, 255, 0) if found else (128, 128, 128)
    cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Circle Detection Test", display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        cv2.imwrite("/tmp/circle_screenshot.jpg", display)
        print("保存: /tmp/circle_screenshot.jpg")

cap.release()
cv2.destroyAllWindows()
