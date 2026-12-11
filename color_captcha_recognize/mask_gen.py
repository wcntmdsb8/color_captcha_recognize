"""基于 LAB 距离的 PS 式软阈值抠图，输出统一白底黑字掩码。

为什么上一版"有时白底黑字、有时黑底白字"：
  旧判据是 `白像素占比 < 0.5 就反色`，有两个抖动源——
  1) generate_ps_mask 输出的是软阈值(0~255 灰阶)，`mask>127` 只是把软边
     硬切一刀，质量差的掩码白占比正好在 0.5 上下，判据随机跨阈值就随机翻；
  2) get_color_kmeans 用 KMEANS_RANDOM_CENTERS，聚类中心每次随机初始化，
     "占比最大簇当背景"逐字逐次都在变，于是有时喂字色有时喂背景色。
  KMeans/HSV 返回的颜色语义本就不固定，靠"占比过半"判背景必然时好时坏。

本版修复：判据换成"最大连通域"。背景无论是否被字切割，始终是连成一片的
最大色块；字笔画面积小、易被切成碎块。比较黑、白两色的最大连通域面积，
谁大谁是背景——该判据不依赖占比，对软边和碎屑噪声都稳。判之前先 Otsu 硬
二值化，从根上消除软掩码在 0.5 抖动的问题。
"""
import cv2
import numpy as np


def _largest_cc_area(bin_img):
    """返回二值图中前景(>0)像素的最大连通域面积。"""
    if int(bin_img.sum()) == 0:
        return 0
    n, labels = cv2.connectedComponents(bin_img.astype(np.uint8))
    if n <= 1:
        return 0
    sizes = np.bincount(labels.ravel())[1:]   # 跳过背景标签 0
    return int(sizes.max())


def polarity(mask):
    """返回 'WB'(白底黑字) / 'BW'(黑底白字)，供调试时把极性写进文件名。"""
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    h, w = mask.shape[:2]
    ring = max(1, min(3, h // 2, w // 2))
    parts = [mask[:ring, :], mask[-ring:, :],
             mask[ring:-ring, :ring], mask[ring:-ring, -ring:]]
    bm = float(np.mean([p.mean() for p in parts]))
    return "WB" if bm >= 128 else "BW"


def normalize_to_white_bg(mask):
    """强制归一为白底黑字。

    步骤：Otsu 硬二值化(消除软掩码 0.5 抖动) -> 比较黑、白两色最大连通域
    面积，面积更大的一侧判为背景 -> 若背景是黑则整体反色。
    不依赖像素占比，对碎屑噪声、贴边裁剪都稳。
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    _, bw = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white = bw > 0
    black = ~white
    if _largest_cc_area(black) > _largest_cc_area(white):
        bw = cv2.bitwise_not(bw)
    return bw


def generate_ps_mask(patch, target_bgr, tolerance):
    """按目标色 LAB 距离生成软掩码，形态学开闭后归一为白底黑字。

    target_bgr 可以是字色或背景色：末尾的连通域归一化会把极性拉回白底黑字，
    调用方无需关心传入颜色到底是字还是背景。返回的是硬二值(0/255)图，
    ddddocr 吃二值图更稳。
    """
    lab_img = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.int16)
    target_lab = cv2.cvtColor(np.uint8([[target_bgr]]),
                              cv2.COLOR_BGR2LAB)[0, 0].astype(np.int16)

    diff = np.linalg.norm(lab_img - target_lab, axis=2)
    mask = np.clip((1 - (diff - tolerance) / 30.0) * 255, 0, 255).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 无论传入的是字色还是背景色，统一归一为白底黑字
    return normalize_to_white_bg(mask)