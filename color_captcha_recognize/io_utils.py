# -*- coding: utf-8 -*-
"""中文路径安全的图片读写工具。"""
import cv2
import numpy as np


def cv_imread(file_path):
    """支持中文路径的 imread。"""
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)


def cv_imwrite(file_path, img):
    """支持中文路径的 imwrite（PNG）。"""
    is_success, im_buf_arr = cv2.imencode(".png", img)
    if is_success:
        im_buf_arr.tofile(file_path)
    return is_success
