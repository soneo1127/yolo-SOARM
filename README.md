# SO101 YOLO Grab & Present

模倣学習を使わず、YOLOv8で物体を検出し、ハードコーディングされたモーションで掴んで前方に差し出すスクリプト。

## セットアップ

```bash
pip install opencv-python ultralytics numpy scservo-sdk
```

## 使い方

### 1. カメラだけテスト (ロボット不要)
```bash
python yolo_grab_and_present.py --dry-run
```

### 2. キャリブレーション (ポーズ値の取得)
```bash
python yolo_grab_and_present.py --calibrate
```
トルクOFFになるので手でアームを動かし、Enterで位置値を読み取れます。
取得した値でスクリプト内の `POSES` 辞書を更新してください。

### 3. 本番実行
```bash
python yolo_grab_and_present.py --port /dev/ttyACM0 --camera 0
```

### 4. 特定の物体だけ掴む
```bash
python yolo_grab_and_present.py --target bottle
```

## オプション一覧

| オプション | 説明 | デフォルト |
|---|---|---|
| `--port` | シリアルポート | `/dev/ttyACM0` |
| `--camera` | カメラ番号 | `0` |
| `--target` | 検出クラス名 (bottle, cup等) | 全物体 |
| `--dry-run` | ロボットなしテスト | off |
| `--calibrate` | キャリブレーション | off |
| `--speed` | サーボ速度 (0-1023) | `150` |

## 動作フロー

1. カメラ画像をYOLOv8で物体検出
2. 5フレーム連続で検出 → 安定確認
3. 画面を3分割 (左/中央/右) してゾーン判定
4. ゾーンに対応するハードコーディングされたモーションで掴みに行く
5. 持ち上げて前に差し出す (3秒保持)
6. リリースしてホームポジションへ戻る

## ポーズのカスタマイズ

`POSES` 辞書を編集してください。`--calibrate` モードで実際のサーボ位置値を取得できます。
STS3215サーボは 0〜4095 の範囲で、2048 が中央 (180°) です。
