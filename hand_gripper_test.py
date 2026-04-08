#!/usr/bin/env python3
"""
YOLO物体認識 → 物体ごとに違うリアクションでアームを動かす
=======================================================
person:     大きくお辞儀 → ブンブン手を振る
spoon:      びっくり仰け反り → ぷるぷる震える
cup:        すくい上げる動き → 差し出す
cell phone: 興味津々で近づく → のぞき込む
bottle:     高く掲げて乾杯
circle:     前方にスタンプ！(OpenCV円検出)

※ ID 1 (shoulder_pan), ID 6 (gripper) 欠損対応
  → ID 2-5 (shoulder_lift, elbow_flex, wrist_flex, wrist_roll) のみ使用

使い方:
  python hand_gripper_test.py --dry-run --camera 1
  python hand_gripper_test.py --port /dev/tty.usbmodem5A460846751 --camera 1
"""

import argparse
import sys
import time
import random

import cv2
import numpy as np

# --- 設定 ---
CAMERA_INDEX = 1
FRAME_WIDTH = 1280
FRAME_HEIGHT = 960
YOLO_MODEL = "yolov8n.pt"
CONFIDENCE = 0.75
DETECT_FRAMES = 8

# 反応する対象クラス
TARGET_CLASSES = {"person", "spoon", "cup", "cell phone", "bottle", "circle"}

# クラスごとの表示色 (BGR)
CLASS_COLORS = {
    "person":     (0, 255, 0),    # 緑
    "spoon":      (0, 165, 255),  # オレンジ
    "cup":        (255, 0, 0),    # 青
    "cell phone": (255, 0, 255),  # マゼンタ
    "bottle":     (0, 255, 255),  # 黄
    "circle":     (255, 255, 0),  # シアン
}

# クラスごとのリアクション名
CLASS_REACTIONS = {
    "person":     "OHAYO! (お辞儀&手振り)",
    "spoon":      "BIKKURI! (びっくり&震え)",
    "cup":        "DOUZO! (すくい上げ&差し出し)",
    "cell phone": "NANI!? (のぞき込み)",
    "bottle":     "KANPAI! (乾杯ポーズ)",
    "circle":     "STAMP! (スタンプ押し!)",
}

MOTORS = {2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex", 5: "wrist_roll"}


# ============================================================
# サーボ制御
# ============================================================

def create_arm(port: str):
    from scservo_sdk import PacketHandler, PortHandler
    ph = PortHandler(port)
    if not ph.openPort():
        print(f"[ERROR] ポート {port} を開けません")
        sys.exit(1)
    ph.setBaudRate(1000000)
    pkt = PacketHandler(0)
    return ph, pkt


def read_positions(pkt, ph):
    pos = {}
    for sid in MOTORS:
        val, res, err = pkt.read2ByteTxRx(ph, sid, 56)
        pos[sid] = val
    return pos


def move_smooth(pkt, ph, targets, duration=0.8, steps=20):
    current = read_positions(pkt, ph)
    for sid in targets:
        pkt.write1ByteTxRx(ph, sid, 40, 1)
    time.sleep(0.02)
    for i in range(1, steps + 1):
        t = i / steps
        for sid in targets:
            val = int(current[sid] + (targets[sid] - current[sid]) * t)
            pkt.write2ByteTxRx(ph, sid, 42, val)
        time.sleep(duration / steps)


def move_fast(pkt, ph, targets):
    """即座に移動（補間なし）"""
    for sid in targets:
        pkt.write1ByteTxRx(ph, sid, 40, 1)
    time.sleep(0.02)
    for sid, val in targets.items():
        pkt.write2ByteTxRx(ph, sid, 42, int(val))


def torque_off(pkt, ph):
    for sid in MOTORS:
        pkt.write1ByteTxRx(ph, sid, 40, 0)


# ============================================================
# ポーズ定義 (生値)
# shoulder_lift(2): ~970, elbow_flex(3): ~3007, wrist_flex(4): ~773, wrist_roll(5): ~1014
# ============================================================

POSE_HOME = {2: 1902, 3: 1814, 4: 2711, 5: 1492}


# ============================================================
# リアクション: person → 大きくお辞儀 & ブンブン手振り
# ============================================================

def react_person(pkt, ph):
    print("[REACT] PERSON: お辞儀 → 手振り")
    H = POSE_HOME

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)

    # 軽くお辞儀
    move_smooth(pkt, ph, {2: H[2]-300, 3: H[3]+300, 4: H[4]+200, 5: H[5]}, duration=1.0)
    time.sleep(0.5)

    # 起き上がり
    move_smooth(pkt, ph, {2: H[2]+100, 3: H[3]-200, 4: H[4]-100, 5: H[5]}, duration=0.8)
    time.sleep(0.3)

    # 手振り (wrist_rollを左右に x2)
    for _ in range(2):
        move_smooth(pkt, ph, {2: H[2]+100, 3: H[3]-200, 4: H[4]-100, 5: H[5]+250}, duration=0.3)
        time.sleep(0.15)
        move_smooth(pkt, ph, {2: H[2]+100, 3: H[3]-200, 4: H[4]-100, 5: H[5]-250}, duration=0.3)
        time.sleep(0.15)

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)


# ============================================================
# リアクション: spoon → びっくり仰け反り & ぷるぷる震え
# ============================================================

def react_spoon(pkt, ph):
    print("[REACT] SPOON: びっくり → 震え")
    H = POSE_HOME

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)

    # 軽く仰け反り
    move_smooth(pkt, ph, {2: H[2]+300, 3: H[3]+300, 4: H[4]-200, 5: H[5]}, duration=0.8)
    time.sleep(0.3)

    # 小さく震える
    base = {2: H[2]+300, 3: H[3]+300, 4: H[4]-200, 5: H[5]}
    for _ in range(8):
        shake = {sid: base[sid] + random.randint(-20, 20) for sid in base}
        move_fast(pkt, ph, shake)
        time.sleep(0.08)

    move_smooth(pkt, ph, H, duration=1.5)
    time.sleep(0.3)


# ============================================================
# リアクション: cup → すくい上げ & 差し出し
# ============================================================

def react_cup(pkt, ph):
    print("[REACT] CUP: すくい上げ → どうぞ")
    H = POSE_HOME

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)

    # 下に降りる
    move_smooth(pkt, ph, {2: H[2]-400, 3: H[3]-200, 4: H[4]+300, 5: H[5]}, duration=1.0)
    time.sleep(0.3)

    # すくい上げ
    move_smooth(pkt, ph, {2: H[2]+200, 3: H[3]+200, 4: H[4]-200, 5: H[5]}, duration=0.8)
    time.sleep(0.3)

    # 前に差し出す
    move_smooth(pkt, ph, {2: H[2]-100, 3: H[3]-100, 4: H[4]+200, 5: H[5]}, duration=0.8)

    # 軽く左右に揺れる x2
    for _ in range(2):
        move_smooth(pkt, ph, {2: H[2]-100, 3: H[3]-100, 4: H[4]+200, 5: H[5]-250}, duration=0.3)
        time.sleep(0.15)
        move_smooth(pkt, ph, {2: H[2]-100, 3: H[3]-100, 4: H[4]+200, 5: H[5]+200}, duration=0.3)
        time.sleep(0.15)

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)


# ============================================================
# リアクション: cell phone → 興味津々のぞき込み
# ============================================================

def react_phone(pkt, ph):
    print("[REACT] PHONE: のぞき込み")
    H = POSE_HOME

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)

    # じわじわ近づく (2段階)
    move_smooth(pkt, ph, {2: H[2]-150, 3: H[3]-150, 4: H[4]+150, 5: H[5]}, duration=0.8)
    time.sleep(0.2)
    move_smooth(pkt, ph, {2: H[2]-300, 3: H[3]-300, 4: H[4]+300, 5: H[5]}, duration=0.8)
    time.sleep(0.3)

    # 首をかしげる
    move_smooth(pkt, ph, {2: H[2]-300, 3: H[3]-300, 4: H[4]+300, 5: H[5]-250}, duration=0.5)
    time.sleep(0.5)
    move_smooth(pkt, ph, {2: H[2]-300, 3: H[3]-300, 4: H[4]+300, 5: H[5]+250}, duration=0.5)
    time.sleep(0.5)

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)


# ============================================================
# メイン
# ============================================================

def react_circle(pkt, ph):
    print("[REACT] CIRCLE: スタンプ押し!!")

    # スタンプポーズ (実機から読み取った値)
    # POSE_STAMP = {2: 2487, 3: 1600, 4: 2928, 5: 1017}
    POSE_STAMP = {2: 2352, 3: 1897, 4: 2870, 5: 1493}

    # ホームポジションから開始
    move_smooth(pkt, ph, POSE_HOME, duration=1.0)
    time.sleep(0.5)

    # スタンプポーズへ
    move_smooth(pkt, ph, POSE_STAMP, duration=2.0)
    time.sleep(2.0)
    
    # さらに押し込む
    push = {2: 2800, 3: POSE_STAMP[3], 4: POSE_STAMP[4], 5: POSE_STAMP[5]}
    move_smooth(pkt, ph, push, duration=2.0)
    time.sleep(1.5)

    # ホームポジションに戻る
    move_smooth(pkt, ph, POSE_HOME, duration=2.0)
    time.sleep(0.5)


def react_bottle(pkt, ph):
    print("[REACT] BOTTLE: 乾杯")
    H = POSE_HOME

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)

    # 持ち上げる
    move_smooth(pkt, ph, {2: H[2]+200, 3: H[3]+200, 4: H[4]-200, 5: H[5]}, duration=0.8)
    time.sleep(0.3)

    # 掲げる
    move_smooth(pkt, ph, {2: H[2]+400, 3: H[3]+400, 4: H[4]-300, 5: H[5]}, duration=0.8)
    time.sleep(0.5)

    # 軽く左右に揺れる x2
    for _ in range(2):
        move_smooth(pkt, ph, {2: H[2]+400, 3: H[3]+400, 4: H[4]-300, 5: H[5]-250}, duration=0.3)
        time.sleep(0.15)
        move_smooth(pkt, ph, {2: H[2]+400, 3: H[3]+400, 4: H[4]-300, 5: H[5]+200}, duration=0.3)
        time.sleep(0.15)

    move_smooth(pkt, ph, H, duration=1.0)
    time.sleep(0.3)


REACTION_MAP = {
    "person":     react_person,
    "spoon":      react_spoon,
    "cup":        react_cup,
    "cell phone": react_phone,
    "bottle":     react_bottle,
    "circle":     react_circle,
}


def main():
    parser = argparse.ArgumentParser(description="YOLO物体認識 → リアクション")
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics")
        sys.exit(1)

    print(f"[YOLO] モデル読み込み中: {YOLO_MODEL}")
    model = YOLO(YOLO_MODEL)
    print("[YOLO] 準備完了")

    print(f"[CAM] カメラ {args.camera} を開いています...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[ERROR] カメラを開けません")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    print("[CAM] 準備完了")

    ph, pkt = None, None
    if not args.dry_run:
        if not args.port:
            print("[ERROR] --port を指定してください")
            sys.exit(1)
        ph, pkt = create_arm(args.port)
        print("[ARM] 接続完了 (ID 2-5)")
        pos = read_positions(pkt, ph)
        print(f"[ARM] 現在位置: {pos}")
        print("[ARM] → ホームポジション")
        move_smooth(pkt, ph, POSE_HOME, duration=1.0)

    print()
    print("=" * 55)
    print("  YOLO物体認識リアクション (ID 2-5)")
    print("  ---------------------------------")
    for cls, reaction in CLASS_REACTIONS.items():
        print(f"    {cls:12s} → {reaction}")
    print("  ---------------------------------")
    print("  'q' で終了")
    print("=" * 55)
    print()

    # クラスごとの連続検出カウント
    detect_counts = {cls: 0 for cls in TARGET_CLASSES}
    reacting = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            results = model(frame, conf=args.confidence, verbose=False)
            display = frame.copy()
            detected_classes = set()

            # --- YOLO検出 ---
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = r.names[cls_id]
                    if cls_name in TARGET_CLASSES:
                        detected_classes.add(cls_name)
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        conf = float(box.conf[0])
                        color = CLASS_COLORS.get(cls_name, (255, 255, 255))
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        label = f"{cls_name} {conf:.2f}"
                        cv2.putText(display, label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # --- OpenCV 円検出 (太い正円のみ) ---
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (9, 9), 2)
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=200,
                param1=100, param2=35, minRadius=40, maxRadius=500,
            )
            if circles is not None:
                for c in np.round(circles[0]).astype(int):
                    cx, cy, radius = c

                    # 輪郭を取って真円度を検証
                    mask = np.zeros(gray.shape, dtype=np.uint8)
                    cv2.circle(mask, (cx, cy), radius + 10, 255, -1)
                    cv2.circle(mask, (cx, cy), max(radius - 10, 0), 0, -1)
                    ring = cv2.bitwise_and(gray, gray, mask=mask)

                    # エッジ検出してリング領域の輪郭を取る
                    edges = cv2.Canny(ring, 80, 200)
                    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    if not contours:
                        continue

                    # 最大輪郭で真円度チェック
                    cnt = max(contours, key=cv2.contourArea)
                    area = cv2.contourArea(cnt)
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter == 0:
                        continue
                    circularity = 4 * np.pi * area / (perimeter * perimeter)

                    # 真円度 0.6以上 & 一定サイズ以上のみ
                    if circularity >= 0.4 and radius >= 40:
                        detected_classes.add("circle")
                        cv2.circle(display, (cx, cy), radius, CLASS_COLORS["circle"], 2)
                        cv2.circle(display, (cx, cy), 3, CLASS_COLORS["circle"], -1)
                        cv2.putText(display, f"CIRCLE r={radius} c={circularity:.2f}",
                                    (cx - 60, cy - radius - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLASS_COLORS["circle"], 2)

            # カウント更新
            triggered_class = None
            for cls in TARGET_CLASSES:
                if cls in detected_classes:
                    detect_counts[cls] = min(detect_counts[cls] + 1, DETECT_FRAMES + 1)
                else:
                    detect_counts[cls] = max(detect_counts[cls] - 1, 0)

                if detect_counts[cls] >= DETECT_FRAMES and not reacting:
                    triggered_class = cls

            # リアクション実行
            if triggered_class and not reacting:
                reacting = True
                reaction_name = CLASS_REACTIONS[triggered_class]
                print(f"\n[DETECT] {triggered_class} 確定! → {reaction_name}")

                if pkt and triggered_class in REACTION_MAP:
                    REACTION_MAP[triggered_class](pkt, ph)
                    # ホームに戻る
                    print("[ARM] → ホームポジション")
                    move_smooth(pkt, ph, POSE_HOME, duration=0.8)

                # カウントリセット
                detect_counts = {cls: 0 for cls in TARGET_CLASSES}
                reacting = False

            # 表示
            y_offset = 30
            for cls in TARGET_CLASSES:
                cnt = detect_counts[cls]
                color = CLASS_COLORS.get(cls, (255, 255, 255))
                bar = "|" * cnt + "." * (DETECT_FRAMES - cnt)
                cv2.putText(display, f"{cls:12s} [{bar}]", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                y_offset += 25

            if args.dry_run:
                cv2.putText(display, "[DRY RUN]", (10, FRAME_HEIGHT - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("YOLO Reaction", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if pkt:
            print("[ARM] → ホームポジション")
            move_smooth(pkt, ph, POSE_HOME, duration=1.0)
            time.sleep(0.3)
            torque_off(pkt, ph)
            ph.closePort()
        print("[INFO] 終了")


if __name__ == "__main__":
    main()
