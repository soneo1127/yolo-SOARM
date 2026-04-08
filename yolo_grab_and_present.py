#!/usr/bin/env python3
"""
SO101 ロボットアーム - YOLO物体認識 → ハードコーディングで掴んで差し出す
==========================================================================
模倣学習を使わず、YOLOv8で物体を検出し、ハードコーディングされた
モーションでオブジェクトを掴んで前方に差し出すスクリプト。

LeRobot の SO101Follower API を使ってアームを制御します。

必要なもの:
  - SO-ARM100 (SO101) ロボットアーム (Feetech STS3215 サーボ)
  - USB カメラ (アームの前方に設置)
  - lerobot 環境 (conda activate lerobot)
  - ultralytics (pip install ultralytics)

使い方:
  # まずポートを確認
  python -m lerobot.find_port

  # ドライランでカメラ+YOLOだけテスト (ロボットなし)
  python yolo_grab_and_present.py --dry-run

  # 本番実行
  python yolo_grab_and_present.py --port /dev/tty.usbmodemXXXX

  # 特定のクラスだけ掴む
  python yolo_grab_and_present.py --port /dev/tty.usbmodemXXXX --target bottle

  # キャリブレーションモード (トルクOFFで手動ポーズ確認)
  python yolo_grab_and_present.py --calibrate --port /dev/tty.usbmodemXXXX
"""

import argparse
import logging
import sys
import time

import cv2
import numpy as np

# ============================================================
# 設定
# ============================================================

# --- カメラ設定 ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- YOLO設定 ---
YOLO_MODEL = "yolov8n.pt"
CONFIDENCE = 0.5
TARGET_CLASS = None  # None = 何でも掴む, "bottle" 等で指定可

# --- 動作設定 ---
MOVE_DELAY = 1.0  # 各ポーズ間のウェイト (秒)
DETECTION_THRESHOLD = 5  # 連続検出回数の閾値

# ============================================================
# ハードコーディングされたポーズ (lerobot正規化値)
# ============================================================
# body joints: -100 ~ +100  (0 が中央)
# gripper:        0 ~ 100   (0=閉, 100=開)
#
# shoulder_pan:  + で左回転, - で右回転
# shoulder_lift: + で後傾, - で前傾
# elbow_flex:    + で畳む, - で伸ばす
# wrist_flex:    + で上向き, - で下向き
# wrist_roll:    + で時計回り, - で反時計回り
#
# ※ 実機のキャリブレーション状態で符号が異なる場合あり。
#   --calibrate で確認してから調整してください。
# ============================================================

POSES = {
    # ホームポジション: 直立
    "home": {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": 0.0,
        "elbow_flex.pos": 0.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 50.0,
    },
    # テーブル観察ポーズ: 少し前傾
    "observe": {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -30.0,
        "elbow_flex.pos": 30.0,
        "wrist_flex.pos": 20.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 50.0,
    },
    # --- 掴み準備 (対象上方へ移動) ---
    "pre_grasp_center": {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -55.0,
        "elbow_flex.pos": 50.0,
        "wrist_flex.pos": 30.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 80.0,
    },
    "pre_grasp_left": {
        "shoulder_pan.pos": 25.0,
        "shoulder_lift.pos": -55.0,
        "elbow_flex.pos": 50.0,
        "wrist_flex.pos": 30.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 80.0,
    },
    "pre_grasp_right": {
        "shoulder_pan.pos": -25.0,
        "shoulder_lift.pos": -55.0,
        "elbow_flex.pos": 50.0,
        "wrist_flex.pos": 30.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 80.0,
    },
    # --- 降下して掴み位置へ ---
    "grasp_down_center": {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -70.0,
        "elbow_flex.pos": 65.0,
        "wrist_flex.pos": 40.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 80.0,
    },
    "grasp_down_left": {
        "shoulder_pan.pos": 25.0,
        "shoulder_lift.pos": -70.0,
        "elbow_flex.pos": 65.0,
        "wrist_flex.pos": 40.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 80.0,
    },
    "grasp_down_right": {
        "shoulder_pan.pos": -25.0,
        "shoulder_lift.pos": -70.0,
        "elbow_flex.pos": 65.0,
        "wrist_flex.pos": 40.0,
        "wrist_roll.pos": 0.0,
        "gripper.pos": 80.0,
    },
    # --- 持ち上げ ---
    "lift_up": {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -15.0,
        "elbow_flex.pos": 20.0,
        "wrist_flex.pos": 0.0,
        "wrist_roll.pos": 0.0,
    },
    # --- 前に差し出す ---
    "present": {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -40.0,
        "elbow_flex.pos": 45.0,
        "wrist_flex.pos": -20.0,
        "wrist_roll.pos": 0.0,
    },
}


# ============================================================
# YOLO 物体検出
# ============================================================

class YOLODetector:
    """YOLOv8 による物体検出"""

    def __init__(self, model_name: str = YOLO_MODEL, confidence: float = CONFIDENCE):
        try:
            from ultralytics import YOLO
        except ImportError:
            print("ERROR: ultralytics が見つかりません → pip install ultralytics")
            sys.exit(1)

        print(f"[YOLO] モデル読み込み中: {model_name}")
        self.model = YOLO(model_name)
        self.confidence = confidence
        print("[YOLO] モデル準備完了")

    def detect(self, frame: np.ndarray, target_class: str | None = None) -> dict | None:
        """
        フレームから物体を検出し、最大面積のものを返す。

        Returns:
            {"class", "confidence", "bbox", "center", "area"} or None
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        best = None
        best_area = 0

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                conf = float(box.conf[0])

                if target_class and cls_name != target_class:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                area = (x2 - x1) * (y2 - y1)

                if area > best_area:
                    best_area = area
                    best = {
                        "class": cls_name,
                        "confidence": conf,
                        "bbox": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "area": area,
                    }
        return best


# ============================================================
# カメラ座標 → ゾーン
# ============================================================

def get_grasp_zone(cx: float, frame_width: int = FRAME_WIDTH) -> str:
    third = frame_width / 3
    if cx < third:
        return "left"
    elif cx < third * 2:
        return "center"
    else:
        return "right"


# ============================================================
# lerobot を使った SO101 制御
# ============================================================

def create_robot(port: str, robot_id: str = "my_so101"):
    """SO101Follower を作成して接続"""
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.so_follower.so_follower import SO101Follower

    config = SO101FollowerConfig(
        port=port,
        id=robot_id,
        disable_torque_on_disconnect=True,
        max_relative_target=None,
    )
    robot = SO101Follower(config)
    robot.connect()
    return robot


def send_pose(robot, pose: dict, delay: float = MOVE_DELAY):
    """ポーズを送信して待機"""
    # ポーズにないキーは現在値を維持するため、現在の観測値をベースにする
    obs = robot.get_observation()
    action = {}
    for key in robot.action_features:
        if key in pose:
            action[key] = pose[key]
        else:
            action[key] = obs[key]
    robot.send_action(action)
    time.sleep(delay)


def set_gripper(robot, value: float, delay: float = 0.5):
    """グリッパーだけ動かす (0=閉, 100=開)"""
    obs = robot.get_observation()
    action = {key: obs[key] for key in robot.action_features}
    action["gripper.pos"] = value
    robot.send_action(action)
    time.sleep(delay)


# ============================================================
# 掴み→差し出しシーケンス
# ============================================================

def execute_grab_sequence(robot, zone: str):
    """ハードコーディングされた掴み→差し出しシーケンス"""
    print(f"\n{'='*50}")
    print(f"  掴みシーケンス開始 (ゾーン: {zone})")
    print(f"{'='*50}")

    # Step 1: グリッパーを開く
    print("[1/6] グリッパーを開く")
    set_gripper(robot, 80.0)

    # Step 2: 掴み準備位置
    print(f"[2/6] 掴み準備位置 ({zone})")
    send_pose(robot, POSES[f"pre_grasp_{zone}"])

    # Step 3: 降下
    print(f"[3/6] 降下 ({zone})")
    send_pose(robot, POSES[f"grasp_down_{zone}"])

    # Step 4: グリッパーを閉じて掴む
    print("[4/6] 掴む!")
    set_gripper(robot, 5.0, delay=0.8)

    # Step 5: 持ち上げ
    print("[5/6] 持ち上げ")
    send_pose(robot, POSES["lift_up"])

    # Step 6: 前に差し出す
    print("[6/6] 前に差し出す")
    send_pose(robot, POSES["present"], delay=1.5)

    # しばらく差し出したまま待機
    print("[HOLD] 3秒間差し出し中...")
    time.sleep(3.0)

    # 離す
    print("[RELEASE] 物体を離す")
    set_gripper(robot, 80.0)
    time.sleep(0.5)

    # ホームへ
    print("[HOME] ホームポジションへ")
    send_pose(robot, POSES["home"], delay=1.5)

    print(f"{'='*50}")
    print(f"  掴みシーケンス完了!")
    print(f"{'='*50}\n")


# ============================================================
# キャリブレーションモード
# ============================================================

def calibrate_mode(port: str):
    """
    トルクOFFで手動ポーズ確認モード。
    手でアームを動かし、Enterで正規化後の値を表示する。
    """
    robot = create_robot(port)

    print("\n[CALIBRATE] トルクOFF → 手でアームを動かしてください")
    print("  Enter で現在位置を表示 / q で終了\n")

    robot.bus.disable_torque()

    try:
        while True:
            user_input = input("  [Enter] 位置読み取り / [q] 終了: ")
            if user_input.strip().lower() == "q":
                break

            obs = robot.get_observation()
            print("\n  --- 現在のジョイント値 (正規化) ---")
            pose_str = "  {\n"
            for key in sorted(obs):
                if key.endswith(".pos"):
                    val = obs[key]
                    print(f"    {key:25s}: {val:7.1f}")
                    pose_str += f'      "{key}": {val:.1f},\n'
            pose_str += "  }"
            print("  ------------------------------------")
            print("\n  # コピペ用:")
            print(pose_str)
            print()

    except KeyboardInterrupt:
        pass

    robot.disconnect()
    print("[CALIBRATE] 終了")


# ============================================================
# メインループ
# ============================================================

def run_grab_and_present(
    port: str | None = None,
    camera_index: int = CAMERA_INDEX,
    target_class: str | None = TARGET_CLASS,
    dry_run: bool = False,
):
    """
    1. カメラで物体検出 (YOLO)
    2. 物体の位置ゾーン (左/中央/右) を判定
    3. ハードコーディングモーションで掴む
    4. 前方に差し出す
    5. ホームに戻る → 次の検出待ち
    """
    # --- YOLO ---
    detector = YOLODetector()

    # --- カメラ ---
    print(f"[CAM] カメラ {camera_index} を開いています...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] カメラを開けませんでした")
        print("  macOS の場合: システム設定 → プライバシーとセキュリティ → カメラ でターミナルを許可")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    print("[CAM] カメラ準備完了")

    # --- ロボット ---
    robot = None
    if not dry_run:
        if port is None:
            print("[ERROR] --port を指定してください (python -m lerobot.find_port で確認)")
            sys.exit(1)
        robot = create_robot(port)
        print("[MOVE] → ホームポジション")
        send_pose(robot, POSES["home"], delay=1.5)
        print("[MOVE] → 観察ポーズ")
        send_pose(robot, POSES["observe"])

    print()
    print("=" * 60)
    print("  YOLO物体検出 → 掴んで差し出し (lerobot SO101)")
    print(f"  ターゲット: {target_class or '全物体 (最大面積優先)'}")
    print("  'q' で終了")
    print("=" * 60)
    print()

    detection_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            # --- YOLO 検出 ---
            detection = detector.detect(frame, target_class)
            display_frame = frame.copy()

            if detection:
                detection_count += 1
                x1, y1, x2, y2 = [int(v) for v in detection["bbox"]]
                cx, cy = detection["center"]
                zone = get_grasp_zone(cx)

                # 描画
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{detection['class']} {detection['confidence']:.2f} [{zone}]"
                cv2.putText(display_frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.circle(display_frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
                cv2.putText(display_frame, f"Stable: {detection_count}/{DETECTION_THRESHOLD}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                # 安定検出 → 掴みシーケンス
                if detection_count >= DETECTION_THRESHOLD:
                    print(f"\n[DETECT] 確定: {detection['class']} "
                          f"(conf={detection['confidence']:.2f}, zone={zone})")

                    if robot:
                        execute_grab_sequence(robot, zone)
                        # 観察ポーズに戻る
                        print("[MOVE] → 観察ポーズ")
                        send_pose(robot, POSES["observe"])

                    detection_count = 0
            else:
                detection_count = max(0, detection_count - 1)

            # ゾーン分割線
            third = FRAME_WIDTH // 3
            cv2.line(display_frame, (third, 0), (third, FRAME_HEIGHT), (128, 128, 128), 1)
            cv2.line(display_frame, (third * 2, 0), (third * 2, FRAME_HEIGHT), (128, 128, 128), 1)
            for label_text, x_pos in [("LEFT", third // 2 - 20),
                                       ("CENTER", third + third // 2 - 30),
                                       ("RIGHT", third * 2 + third // 2 - 25)]:
                cv2.putText(display_frame, label_text, (x_pos, FRAME_HEIGHT - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)

            if dry_run:
                cv2.putText(display_frame, "[DRY RUN]", (10, FRAME_HEIGHT - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("SO101 YOLO Grab & Present", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if robot:
            print("[HOME] ホームポジションへ")
            send_pose(robot, POSES["home"], delay=1.5)
            robot.disconnect()
        print("[INFO] 終了")


# ============================================================
# エントリーポイント
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SO101 YOLO物体認識 → 掴んで差し出し (lerobot版)"
    )
    parser.add_argument("--port", type=str, default=None,
                        help="シリアルポート (python -m lerobot.find_port で確認)")
    parser.add_argument("--robot-id", type=str, default="my_so101",
                        help="ロボットID (キャリブレーション保存名)")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX,
                        help="カメラインデックス")
    parser.add_argument("--target", type=str, default=None,
                        help="検出対象クラス名 (例: bottle, cup, cell phone)")
    parser.add_argument("--dry-run", action="store_true",
                        help="ロボットなしでカメラ+YOLOだけテスト")
    parser.add_argument("--calibrate", action="store_true",
                        help="キャリブレーションモード (トルクOFFでポーズ確認)")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE,
                        help="YOLO検出閾値")

    args = parser.parse_args()
    CONFIDENCE = args.confidence

    if args.calibrate:
        if not args.port:
            print("--port を指定してください")
            sys.exit(1)
        calibrate_mode(args.port)
    else:
        run_grab_and_present(
            port=args.port,
            camera_index=args.camera,
            target_class=args.target,
            dry_run=args.dry_run,
        )
