# -*- coding: utf-8 -*-
"""
逆向生成 trackList（双坐标系版）

坐标系说明（根据对示例数据的观察）：
  - click 事件：使用【验证码图片内部坐标系】，原点 = 图片左上角，范围 (0,0)~(BG_W,BG_H)
  - move  事件：使用【屏幕/视口坐标系】，原点 = 屏幕左上角
  两者通过 IMAGE_OFFSET 换算：screen = image_pos + IMAGE_OFFSET

输入：四个点击坐标（图片坐标系，按点击先后顺序）
输出：结构与示例一致：genid / gendata / yzmbDto
"""
import config as CONFIG
import json
import random
import time
import uuid
import numpy as np

# ========== 1. 输入 ==========
SEED = None         # 固定数字可复现同一轨迹

if SEED is not None:
    random.seed(SEED)
    np.random.seed(SEED)


# ========== 2. 拟人轨迹生成 ==========
def smooth_noise(n, amp=1.2):
    w = np.cumsum(np.random.uniform(-1, 1, n + 20))
    k = np.ones(15) / 15
    w = np.convolve(w, k, mode='valid')[:n]
    w = w - np.linspace(w[0], w[-1], n)
    return w / (np.abs(w).max() + 1e-9) * amp

def bezier(p0, p1):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    L = np.hypot(*d)
    bend = random.uniform(0.10, 0.30) * L * random.choice([-1, 1])
    mid = (p0 + p1) / 2
    perp = np.array([-d[1], d[0]]) / (L + 1e-9)
    return p0, mid + perp * bend, p1

def gen_segment(screen_p0, screen_p1, t_start):
    """在两个【屏幕坐标】点之间生成一段拟人移动"""
    pts = []
    P0, C, P1 = bezier(screen_p0, screen_p1)
    dist = float(np.hypot(*(P1 - P0)))
    dur = max(180.0, 60 + 0.45 * dist + random.uniform(-30, 60))
    n = max(8, int(dur / CONFIG.INTERVAL))

    tt = np.linspace(0, 1, n)
    speed = np.sin(np.pi * tt) ** 0.65 + 0.12
    u = np.cumsum(speed)
    u /= u[-1]

    curve = ((1 - u) ** 2)[:, None] * P0 + (2 * (1 - u) * u)[:, None] * C + (u ** 2)[:, None] * P1
    curve[:, 0] += smooth_noise(n, 1.0)
    curve[:, 1] += smooth_noise(n, 1.0)

    t = t_start
    for i in range(n):
        pts.append({'x': int(round(curve[i, 0])),
                    'y': int(round(curve[i, 1])),
                    'type': 'move', 't': int(round(t))})
        t += CONFIG.INTERVAL + random.uniform(-2.5, 2.5)
    return pts, t


# ========== 3. 组装 ==========
def build():
    off = np.array(CONFIG.IMAGE_OFFSET, float)
    clicks_screen = [np.array(c, float) + off for c in CONFIG.CLICKS]  # 图片坐标 -> 屏幕坐标

    track = []
    # 起始点击（记录图片坐标）
    track.append({'x': CONFIG.CLICKS[0][0], 'y': CONFIG.CLICKS[0][1], 'type': 'click', 't': 0})
    t = 0.0
    for i in range(1, len(clicks_screen)):
        pause = random.uniform(120, 400)
        moves, t = gen_segment(clicks_screen[i - 1], clicks_screen[i], t + pause)
        track.extend(moves)
        track.append({'x': CONFIG.CLICKS[i][0], 'y': CONFIG.CLICKS[i][1],  # 记录图片坐标
                      'type': 'click', 't': int(round(t))})
    return track

track = build()
start_ts = int(time.time() * 1000)
result = {
    'genid': 'WORD_IMAGE_CLICK_' + uuid.uuid4().hex,
    'gendata': {
        'bgImageWidth': CONFIG.BG_W,
        'bgImageHeight': CONFIG.BG_H,
        'startTime': start_ts,
        'stopTime': start_ts + track[-1]['t'],
        'trackList': track,
    },
    'yzmbDto': {'jsdx': CONFIG.JSDX},  # 手机号
}

with open('gen_track_output.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False)

moves = [p for p in track if p['type'] == 'move']
if CONFIG.DEBUG:
    print(f'事件总数: {len(track)}, move: {len(moves)}, click: {len(track) - len(moves)}, 总时长: {track[-1]["t"]} ms')
    print(f'move 屏幕坐标范围: x [{min(p["x"] for p in moves)}, {max(p["x"] for p in moves)}], '
        f'y [{min(p["y"] for p in moves)}, {max(p["y"] for p in moves)}]')
    print(f'click 图片坐标: {[(p["x"], p["y"]) for p in track if p["type"] == "click"]}')
    print('已保存: gen_track_output.json')