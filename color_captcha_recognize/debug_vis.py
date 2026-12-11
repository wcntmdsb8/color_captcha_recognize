"""调试可视化：把处理过程中的掩码 / 旋转结果落盘，方便肉眼核对。"""
import os
import glob
import cv2
import numpy as np


def clean_debug_dir(out_dir, patterns=("*.png", "*.jpg")):
    """清空调试目录里的旧图片，返回删除数量。"""
    if not os.path.isdir(out_dir):
        return 0
    removed = 0
    for pat in patterns:
        for f in glob.glob(os.path.join(out_dir, pat)):
            try:
                os.remove(f)
                removed += 1
            except OSError:
                pass
    return removed


def to_bgr(img):
    """灰度 / BGRA 统一转成 BGR，便于画文字与拼接。"""
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def build_montage(items, height=140, pad=10, label_h=26):
    """把 [(label, img), ...] 统一缩放到同一高度后横向拼接。

    旋转后每张图尺寸都不同（扩画幅），这里按高度归一化，
    这样一张图就能横向对比 0/15/30/45/60 度的效果。
    """
    tiles = []
    for label, img in items:
        bgr = to_bgr(img)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        scale = float(height) / max(h, 1)
        nw = max(1, int(round(w * scale)))
        bgr = cv2.resize(bgr, (nw, height), interpolation=cv2.INTER_NEAREST)
        canvas = np.full((label_h + height, nw + pad, 3), 255, np.uint8)
        canvas[label_h:, pad:pad + nw] = bgr
        cv2.putText(canvas, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
    if not tiles:
        return None
    return np.hstack(tiles)