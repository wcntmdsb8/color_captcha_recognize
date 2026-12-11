# -*- coding: utf-8 -*-
"""交互式字符框标注与坐标读写。"""
import os

import cv2

import config
from io_utils import cv_imread


def label_boxes():
    """鼠标拖框标注，q 保存退出，z 撤销；坐标写入 config.BOXES_FILE。"""
    if not os.path.exists(config.IMG_PATH):
        print("❌ 标注失败：图片不存在")
        return False

    WIN_NAME = "字符框标注 | z撤销 q保存退出"
    img = cv_imread(config.IMG_PATH)
    origin_img = img.copy()
    canvas = img.copy()
    boxes = []
    drawing = False
    ix, iy = -1, -1

    def mouse_callback(event, x, y, flags, param):
        nonlocal ix, iy, drawing, canvas
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                temp = canvas.copy()
                cv2.rectangle(temp, (ix, iy), (x, y), (0, 255, 0), 2)
                cv2.imshow(WIN_NAME, temp)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            x1, y1 = min(ix, x), min(iy, y)
            w, h = abs(x - ix), abs(y - iy)
            boxes.append([x1, y1, w, h])
            print(f"新增框：[{x1}, {y1}, {w}, {h}]")
            _redraw()

    def _redraw():
        nonlocal canvas
        canvas = origin_img.copy()
        for b in boxes:
            bx, by, bw, bh = b
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cv2.imshow(WIN_NAME, canvas)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN_NAME, mouse_callback)
    cv2.imshow(WIN_NAME, canvas)

    print("\n==== 标注说明 ====")
    print("鼠标左键拖动绘制字符框 | 按 z 撤销 | 按 q 保存并退出")

    while True:
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('z'):
            if boxes:
                boxes.pop()
                _redraw()
    cv2.destroyAllWindows()

    if not boxes:
        print("❌ 未标注任何框")
        return False

    with open(config.BOXES_FILE, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(f"{b[0]},{b[1]},{b[2]},{b[3]}\n")
    print(f"✅ 标注完成，坐标已保存到 {config.BOXES_FILE}")
    return True


def load_boxes():
    """读取 config.BOXES_FILE，返回 [[x,y,w,h], ...]；无内容返回 None。"""
    if not os.path.exists(config.BOXES_FILE):
        return None
    boxes = []
    with open(config.BOXES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            arr = list(map(int, line.split(",")))[:4]
            if len(arr) == 4:
                boxes.append(arr)
    return boxes if boxes else None
