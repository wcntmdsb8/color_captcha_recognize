# -*- coding: utf-8 -*-
"""扩画幅旋转，背景填充白色。"""
import cv2
import numpy as np


def rotate_image(img, angle):
    """逆时针旋转图像，背景填充为白色（255），避免影响 OCR。"""
    if angle == 0:
        return img

    h, w = img.shape[:2]
    # 获取旋转矩阵（中心点，角度，缩放）
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

    # 计算旋转后图像的新宽高
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # 调整旋转矩阵以考虑平移
    M[0, 2] += (new_w / 2) - w / 2
    M[1, 2] += (new_h / 2) - h / 2

    # 执行旋转，边界填充为白色 (255, 255, 255)
    rotated = cv2.warpAffine(img, M, (new_w, new_h), borderValue=(255, 255, 255))
    return rotated
