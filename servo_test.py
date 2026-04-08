#!/usr/bin/env python3
"""
SO-101 サーボ接続テスト (v2)
============================
1つのバスで全モーターをまとめてスキャン＆動作テスト。

使い方:
  python servo_test.py --port /dev/tty.usbmodem5A460846751
"""

import argparse
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="SO-101 サーボテスト")
    parser.add_argument("--port", type=str, default="/dev/tty.usbmodem5A460846751")
    args = parser.parse_args()

    # scservo SDKを直接使ってローレベルでスキャン
    try:
        from scservo_sdk import PacketHandler, PortHandler, COMM_SUCCESS
    except ImportError:
        print("ERROR: pip install scservo-sdk")
        sys.exit(1)

    port = PortHandler(args.port)
    if not port.openPort():
        print(f"[ERROR] ポート {args.port} を開けません")
        sys.exit(1)

    port.setBaudRate(1000000)  # STS3215 デフォルト
    pkt = PacketHandler(0)  # protocol 0 for SCS/STS

    print(f"[SCAN] ポート: {args.port}")
    print(f"[SCAN] ボーレート: 1000000")
    print(f"[SCAN] ID 0-20 をスキャン中...\n")

    found_ids = []
    for servo_id in range(0, 21):
        model, result, error = pkt.ping(port, servo_id)
        if result == COMM_SUCCESS:
            # 現在位置を読む (アドレス56, 2バイト = Present_Position)
            pos, res2, err2 = pkt.read2ByteTxRx(port, servo_id, 56)
            pos_str = f"位置={pos}" if res2 == COMM_SUCCESS else "位置読取失敗"
            print(f"  [OK] ID {servo_id}: model={model}, {pos_str}")
            found_ids.append(servo_id)
        else:
            print(f"  [--] ID {servo_id}: 応答なし")

    id_to_name = {
        1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
        4: "wrist_flex", 5: "wrist_roll", 6: "gripper",
    }

    print(f"\n{'='*50}")
    print(f"  検出: {len(found_ids)} モーター")
    for sid in found_ids:
        name = id_to_name.get(sid, "unknown")
        print(f"    ID {sid} = {name}")
    missing = [f"ID {i} ({id_to_name[i]})" for i in range(1, 7) if i not in found_ids]
    if missing:
        print(f"  欠損: {', '.join(missing)}")
    print(f"{'='*50}\n")

    if not found_ids:
        print("[ERROR] モーターが見つかりません。ケーブルと電源を確認してください。")
        port.closePort()
        sys.exit(1)

    # 動作テスト
    ans = input("動作テストしますか？ (y/N): ").strip().lower()
    if ans != "y":
        port.closePort()
        print("[終了]")
        return

    print("\n[テスト] 各モーターを少し動かして戻します")
    for sid in found_ids:
        name = id_to_name.get(sid, f"id{sid}")
        # 現在位置を読む
        pos, _, _ = pkt.read2ByteTxRx(port, sid, 56)
        target = pos + 50  # +50 step (~4.4°)

        # トルクON (アドレス40)
        pkt.write1ByteTxRx(port, sid, 40, 1)
        time.sleep(0.05)

        print(f"  {name} (ID {sid}): {pos} → {target} ...", end="", flush=True)
        # Goal Position書き込み (アドレス42, 2バイト)
        pkt.write2ByteTxRx(port, sid, 42, target)
        time.sleep(0.8)
        # 戻す
        pkt.write2ByteTxRx(port, sid, 42, pos)
        time.sleep(0.8)
        print(" OK")

    # トルクOFF
    for sid in found_ids:
        pkt.write1ByteTxRx(port, sid, 40, 0)

    port.closePort()
    print("\n[完了] テスト終了")


if __name__ == "__main__":
    main()
