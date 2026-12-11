# -*- coding: utf-8 -*-
"""
trackList 轨迹可视化脚本（双坐标系版）

坐标系说明：
  - click 事件：验证码图片内部坐标系，原点 = 图片左上角
  - move  事件：屏幕/视口坐标系，原点 = 屏幕左上角
画图时通过 IMAGE_OFFSET 把 click 换算到屏幕坐标系统一展示。
"""
import json
import move_path.config as CONFIG
import statistics
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 1. 数据入口：替换成你新的数据 ==========



# ========== 2. 解析 ==========
def load_track(data):
    if isinstance(data, str):
        data = json.loads(data)
    if isinstance(data, dict):
        if 'trackList' in data:
            return data['trackList']
        return data['gendata']['trackList']
    if isinstance(data, list):
        return data
    raise ValueError('无法解析数据格式')


def report(track):
    moves = [p for p in track if p['type'] == 'move']
    clicks = [p for p in track if p['type'] == 'click']
    ts = sorted(p['t'] for p in track)
    diffs = [b - a for a, b in zip(ts, ts[1:])]
    if diffs:
        print(f'事件总数: {len(track)}  move: {len(moves)}  click: {len(clicks)}')
        print(f'总时长: {ts[-1] - ts[0]} ms')
        print(f'记录间隔: 中位数 {statistics.median(diffs)} ms, '
              f'平均 {statistics.mean(diffs):.1f} ms, '
              f'最小 {min(diffs)} ms, 最大 {max(diffs)} ms')
        if moves:
            print(f'move 屏幕坐标范围: x [{min(p["x"] for p in moves)}, {max(p["x"] for p in moves)}], '
                  f'y [{min(p["y"] for p in moves)}, {max(p["y"] for p in moves)}]')
        print(f'click 图片坐标: {[(p["x"], p["y"]) for p in clicks]}')
    return moves, clicks


# ========== 3. 画图（统一到屏幕坐标系） ==========
def plot(track, moves, clicks):
    OX, OY = CONFIG.IMAGE_OFFSET
    mx = [p['x'] for p in moves]
    my = [p['y'] for p in moves]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor('#f5f5f5')

    # 图片在屏幕坐标系下的位置
    ax.add_patch(Rectangle((OX, OY), CONFIG.BG_W, CONFIG.BG_H, fill=True,
                           facecolor="#d0f0d0", edgecolor='gray', linestyle='--'))
    ax.text(OX + CONFIG.BG_W / 2, OY + 15, f'验证码图片 (屏幕坐标 {OX},{OY} 起)',
            ha='center', color='gray', fontsize=9)

    if moves:
        ax.plot(mx, my, '-', color='steelblue', linewidth=1.2, label='屏幕坐标移动轨迹\nScreen-coord move path')
        ax.plot(mx[0], my[0], 'o', color='green', markersize=8, label='起点\nStart')
        ax.plot(mx[-1], my[-1], 'o', color='orange', markersize=8, label='终点\nEnd')

    for i, c in enumerate(clicks, 1):
        sx, sy = c['x'] + OX, c['y'] + OY   # click 图片坐标 -> 屏幕坐标
        ax.plot(sx, sy, 'r*', markersize=18)
        ax.annotate(f'click{i} (t={c["t"]}ms)\n图片坐标({c["x"]},{c["y"]})',
                    (sx, sy), textcoords='offset points',
                    xytext=(8, 8), color='red', fontsize=8)

    # 坐标范围：覆盖 move 轨迹和图片区域
    allx = mx + [OX, OX + CONFIG.BG_W]
    ally = my + [OY, OY + CONFIG.BG_H]
    ax.set_xlim(min(allx) - 30, max(allx) + 30)
    ax.set_ylim(max(ally) + 40, min(ally) - 30)   # y 向下为正
    ax.set_xlabel('x（屏幕坐标）- Screen-coord x')
    ax.set_ylabel('y（屏幕坐标，向下为正）- Screen-coord y (downward positive)')
    ax.set_title('trackList 轨迹图（双坐标系统）\n Track visualization (dual coordinate systems)', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CONFIG.OUT, dpi=120)
    print(f'图已保存: {CONFIG.OUT}')
    plt.show()


if __name__ == '__main__':
    track = load_track(CONFIG.DATA)
    moves, clicks = report(track)
    plot(track, moves, clicks)