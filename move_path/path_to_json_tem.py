# -*- coding: utf-8 -*-
"""
基于真人模板 https_json.json 生成伪造轨迹
规则：
1. trackList内部所有事件的 "t" 完全沿用模板，不改动；事件数量、时间间隔和真人完全一致
2. 只替换 click(图片局部坐标)、move(屏幕视口坐标)
3. 更新 genid / startTime / stopTime
"""
import json
import uuid
import time
import numpy as np
# import move_path.config as CONFIG
import config as CONFIG
# =================================================

def generate_by_template(template_path, clicks_image, offset):
    # 1.读取模板完整结构
    with open(template_path, "r", encoding="utf-8") as f:
        root = json.load(f)
    template_track = root["gendata"]["trackList"]

    click_idx_list = [i for i, item in enumerate(template_track) if item["type"] == "click"]
    if len(click_idx_list) != len(clicks_image):
        raise ValueError(
            f"模板中click数量:{len(click_idx_list)}，你输入点击点数量:{len(clicks_image)}，两者必须相等！\n"
            "去看模板https_json.json有多少个click，CLICKS_IMAGE_COORD填相同个数"
        )

    # 把图片坐标转为屏幕坐标
    clicks_screen = [np.array(p, float) + offset for p in clicks_image]

    # 2. 贝塞尔生成整条move路径点（屏幕坐标系），填充模板的move位置
    def bezier(p0, p1):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        L = np.hypot(*d)
        bend = np.random.uniform(0.10, 0.30) * L * np.random.choice([-1, 1])
        mid = (p0 + p1) / 2
        perp = np.array([-d[1], d[0]]) / (L + 1e-9)
        return p0, mid + perp * bend, p1

    def smooth_noise(n, amp=1.2):
        w = np.cumsum(np.random.uniform(-1, 1, n + 20))
        k = np.ones(15) / 15
        w = np.convolve(w, k, mode='valid')[:n]
        w = w - np.linspace(w[0], w[-1], n)
        return w / (np.abs(w).max() + 1e-9) * amp

    new_track = []
    ptr = 0  # 当前模板数组游标
    for click_pos_idx, click_template_index in enumerate(click_idx_list):
        # 当前click屏幕坐标
        curr_click_screen = clicks_screen[click_pos_idx]
        curr_click_image = clicks_image[click_pos_idx]

        # 从ptr到click_template_index之间全部是move事件
        move_segment_len = click_template_index - ptr
        if move_segment_len > 0:
            # 上一个点击屏幕点
            prev_screen = clicks_screen[click_pos_idx - 1] if click_pos_idx > 0 else curr_click_screen

            # 生成move_segment_len个move屏幕点，数量严格等于模板move个数
            n_points = move_segment_len
            P0, C, P1 = bezier(prev_screen, curr_click_screen)
            tt = np.linspace(0, 1, n_points)
            speed = np.sin(np.pi * tt) ** 0.65 + 0.12
            u = np.cumsum(speed)
            u /= u[-1]

            curve = ((1 - u) ** 2)[:, None] * P0 + (2 * (1 - u) * u)[:, None] * C + (u ** 2)[:, None] * P1
            curve[:, 0] += smooth_noise(n_points, 1.0)
            curve[:, 1] += smooth_noise(n_points, 1.0)

            # 取出模板里这一段所有move的t，**t完全照搬模板，只替换x,y**
            for i in range(n_points):
                template_item = template_track[ptr + i]
                new_move = {
                    "x": int(round(curve[i, 0])),
                    "y": int(round(curve[i, 1])),
                    "type": "move",
                    "t": template_item["t"]
                }
                new_track.append(new_move)
            ptr += move_segment_len

        # 处理click事件：t照搬模板，x,y使用图片局部坐标
        tpl_click_item = template_track[ptr]
        new_click = {
            "x": curr_click_image[0],
            "y": curr_click_image[1],
            "type": "click",
            "t": tpl_click_item["t"]
        }
        new_track.append(new_click)
        ptr += 1

    # ========= 更新外层元信息 =========
    now_ms = int(time.time() * 1000)
    root["genid"] = "WORD_IMAGE_CLICK_" + uuid.uuid4().hex
    root["gendata"]["trackList"] = new_track
    root["gendata"]["startTime"] = now_ms
    root["gendata"]["stopTime"] = now_ms + new_track[-1]["t"]

    with open(CONFIG.OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(root, f, ensure_ascii=False, indent=4)

    # 打印统计
    moves = [p for p in new_track if p["type"] == "move"]
    clicks = [p for p in new_track if p["type"] == "click"]

    if CONFIG.DEBUG:
        print(f"已输出 {CONFIG.OUTPUT_PATH}")
        print(f"总事件数 {len(new_track)}, move:{len(moves)}, click:{len(clicks)}")
        print(f"click图片坐标列表：{[(c['x'], c['y']) for c in clicks]}")
        print(f"move坐标范围 x:[{min(p['x'] for p in moves)},{max(p['x'] for p in moves)}] y:[{min(p['y'] for p in moves)},{max(p['y'] for p in moves)}]")
    return root


if __name__ == "__main__":
    generate_by_template(
        template_path= CONFIG.TEMPLATE_PATH,
        clicks_image=CONFIG.CLICKS_IMAGE_COORD,
        offset=CONFIG.IMAGE_OFFSET
    )
