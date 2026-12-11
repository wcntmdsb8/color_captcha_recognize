# -*- coding: utf-8 -*-

"""基于 LAB 距离的 PS 式软阈值抠图，输出统一白底黑字掩码。

修复：四个取色算法返回的颜色语义不统一（Center/Edge 偏字色，
KMeans/HSV 可能返回背景色），导致同一套抠图逻辑下极性忽白底忽黑底。
本模块不再依赖传入色的语义，最后用前景占比强制归一为白底黑字。
"""
import cv2
import numpy as np


def normalize_to_white_bg(mask):
    """强制归一为白底黑字：白色（背景）像素应占多数。

    判据用前景/背景像素占比，而非边框均值——单字裁剪常贴边，
    边框会被字像素污染导致误判，占比法不受贴边影响。
    仅当黑(0)像素多于白(255)像素时反色（正常验证码字前景不会过半）。
    """
    binm = mask > 127                      # 白色像素
    white_ratio = float(binm.sum()) / binm.size
    if white_ratio < 0.5:                  # 白不是背景 -> 极性反了
        return cv2.bitwise_not(mask)
    return mask


def generate_ps_mask(patch, target_bgr, tolerance):
    """按目标色 LAB 距离生成软掩码，形态学开闭后归一为白底黑字。

    target_bgr 可以是字色或背景色：函数末尾的归一化会把极性拉回
    白底黑字，调用方无需关心传入颜色到底是字还是背景。
    """
    lab_img = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.int16)
    target_lab = cv2.cvtColor(np.uint8([[target_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.int16)

    diff = np.linalg.norm(lab_img - target_lab, axis=2)
    mask = np.clip((1 - (diff - tolerance) / 30.0) * 255, 0, 255).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 无论传入的是字色还是背景色，统一归一为白底黑字
    return normalize_to_white_bg(mask)