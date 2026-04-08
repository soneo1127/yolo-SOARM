#!/usr/bin/env python3
"""サーボ単体テスト (引数でID指定可)"""
import sys
import time
from scservo_sdk import PacketHandler, PortHandler

sid = int(sys.argv[1]) if len(sys.argv) > 1 else 3
port = sys.argv[2] if len(sys.argv) > 2 else "/dev/tty.usbmodem5A460846751"

ph = PortHandler(port)
ph.openPort()
ph.setBaudRate(1000000)
pkt = PacketHandler(0)

# 現在位置読み取り
pos, _, _ = pkt.read2ByteTxRx(ph, sid, 56)
print(f"ID {sid} 現在位置: {pos}")

# トルクON
pkt.write1ByteTxRx(ph, sid, 40, 1)
time.sleep(0.05)

# 広い範囲で動かす
targets = [500, 1000, 1500, 2000, 2500, 3000, 2000, 1000, pos]
for t in targets:
    print(f"  → {t} ...", end="", flush=True)
    pkt.write2ByteTxRx(ph, sid, 42, t)
    time.sleep(1.0)
    actual, _, _ = pkt.read2ByteTxRx(ph, sid, 56)
    print(f" 実測: {actual}")

pkt.write1ByteTxRx(ph, sid, 40, 0)
ph.closePort()
print("完了")
