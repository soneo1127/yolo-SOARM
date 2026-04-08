# yolo-SOARM

SO-101ロボットアーム + YOLOv8 + OpenCV で物体認識 → ハードコーディングでリアクションするデモ。

模倣学習を使わず、scservo SDK でサーボを直接制御。

## 動作確認済み

- **hand_gripper_test.py** — メインスクリプト。YOLOv8 + OpenCV円検出で物体ごとに異なるリアクション
  - person: お辞儀 → 手振り
  - spoon: びっくり仰け反り → 震え
  - cup: すくい上げ → 差し出し
  - cell phone: のぞき込み
  - bottle: 乾杯ポーズ
  - 丸(円): スタンプ押し (OpenCV HoughCircles)
- **circle_test.py** — 円検出のみのテスト (ロボットなし)
- **servo_test.py** — サーボ接続確認 & 動作テスト (scservo SDK直接)

## 必要なもの

- SO-101 ロボットアーム (Feetech STS3215)
- USB カメラ (Logitech C270等)
- Python 3.13+

## セットアップ

```bash
pip install opencv-python ultralytics scservo-sdk
```

## 使い方

### サーボ接続確認
```bash
python servo_test.py --port /dev/tty.usbmodem5A460846751
```

### 円検出テスト (ロボットなし)
```bash
python circle_test.py
```

### 本番実行
```bash
python hand_gripper_test.py --port /dev/tty.usbmodem5A460846751 --camera 1
```

### ドライラン (カメラ+YOLOだけ、ロボットなし)
```bash
python hand_gripper_test.py --dry-run --camera 1
```

## 注意

- 現在 ID 1 (shoulder_pan) と ID 6 (gripper) が未接続のため、ID 2-5 のみで動作
- サーボ電圧が 5.2V (USB給電) のためトルク不足気味。7.4V電源アダプタ推奨
- ポーズ値はスクリプト内の `POSE_HOME`, `POSE_STAMP` 等を直接編集して調整
