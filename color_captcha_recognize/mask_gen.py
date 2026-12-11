# -*- coding: utf-8 -*-
"""基于 LAB 距离的 PS 式软阈值抠图，输出白底黑字掩码。"""
import cv2
import numpy as np


def generate_ps_mask(patch, target_bgr, tolerance):
    """按目标色 LAB 距离生成软掩码，形态学开闭后取反为白底黑字。"""
    lab_img = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.int16)
    target_lab = cv2.cvtColor(np.uint8([[target_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.int16)

    diff = np.linalg.norm(lab_img - target_lab, axis=2)
    mask = np.clip((1 - (diff - tolerance) / 30.0) * 255, 0, 255).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 白底黑字
    return cv2.bitwise_not(mask)
