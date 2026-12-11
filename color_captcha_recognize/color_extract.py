# -*- coding: utf-8 -*-
"""四种取色算法：中心区、边缘、KMeans、HSV 高饱和。"""
import cv2
import numpy as np


def get_color_center(patch):
    """取 patch 中心区（20% 范围）像素中位数作为主色。"""
    h, w = patch.shape[:2]
    cy, cx = h // 2, w // 2
    size_y, size_x = max(3, int(h * 0.2)), max(3, int(w * 0.2))
    region = patch[max(0, cy - size_y):min(h, cy + size_y),
                   max(0, cx - size_x):min(w, cx + size_x)]
    if region.size == 0:
        return (0, 0, 0)
    return tuple(int(x) for x in np.median(region.reshape(-1, 3), axis=0))


def get_color_edge(patch):
    """取 Canny 边缘像素的中位数颜色作为主色。"""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edge_pixels = patch[edges > 0]
    if len(edge_pixels) == 0:
        return (0, 0, 0)
    return tuple(int(x) for x in np.median(edge_pixels, axis=0))


def get_color_kmeans(patch, k=4):
    """KMeans 聚类，取与背景簇（占比最大）在 LAB 空间距离最远的簇作为主色。"""
    pixels = patch.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    counts = np.bincount(labels.flatten())
    bg_index = np.argmax(counts)
    bg_color = centers[bg_index]
    bg_lab = cv2.cvtColor(np.uint8([[bg_color]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)

    max_dist = -1
    target_color = bg_color
    for i, c in enumerate(centers):
        if i == bg_index:
            continue
        c_lab = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        dist = np.linalg.norm(c_lab - bg_lab)
        if dist > max_dist:
            max_dist = dist
            target_color = c
    return tuple(int(x) for x in target_color)


def get_color_hsv(patch):
    """取 HSV 中饱和度前 5% 像素的中位数颜色作为主色。"""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    thresh = np.percentile(s, 95)
    mask = s >= thresh
    pixels = patch[mask]
    if len(pixels) == 0:
        return (0, 0, 0)
    return tuple(int(x) for x in np.median(pixels, axis=0))
