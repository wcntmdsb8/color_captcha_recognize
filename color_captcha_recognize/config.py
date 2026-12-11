# -*- coding: utf-8 -*-
"""全局配置：验证码接口、路径、容差/角度测试范围、目标字符池，以及 ddddocr 单例。"""
import os

# ====================== 接口与路径 ======================
CAPTCHA_URL = "https://uis.zafu.edu.cn/cas/interactiveCaptcha?type=WORD_IMAGE_CLICK"  # 验证码接口 URL
IMG_PATH = "captcha.png"
TAR_PATH = "template.png"
BOXES_FILE = "boxes.txt"

DEBUG_PRINT = True
# DEBUG_PRINT = False

EVERY_RUN_DOWNLOAD = True  # 每次运行都下载验证码图片
# EVERY_RUN_DOWNLOAD = False  # 使用本地已有的验证码图片(测试)


# 容差测试范围: [10, 20, 30, 40]
TOLERANCE_LIST = [10, 20, 30, 40]
# 旋转角度测试范围 (逆时针为正): [0, 15, 30, 45, 60]
ANGLE_LIST = [0, 15, 30, 45, 60]

# 输出目录
OUT_DIR = "debug_masks"
os.makedirs(OUT_DIR, exist_ok=True)

# ================= ddddocr 全局单例 =================
try:
    import ddddocr
    print("正在加载 ddddocr 模型...")
    ocr = ddddocr.DdddOcr(show_ad=False)
    HAS_DDDDOCR = True
except ImportError:
    print("❌ 未安装 ddddocr")
    ocr = None
    HAS_DDDDOCR = False

# ====================== 调试落盘开关 ======================
CLEAN_DEBUG_DIR = True    # 每次运行前清空旧的调试图
SAVE_PATCH = True         # 保存每个字的原始裁剪块
SAVE_ALL_MASKS = True     # 保存每个 (色, 容差, 角度) 的掩码
SAVE_MONTAGE = True       # 保存 5 个旋转角度横向对比图
SAVE_HITS = True          # 单独保存 OCR 命中的那张图

# ====================== 命中即停 / 提前完成 ======================
# 目标字符池：把你期望被识别出来的字填进来（按字逐个匹配，不要求顺序）。
# 例：TARGET_CHARS = list("杨炭精灵")   # 这张图里要认出这些字
# 留空 [] 则关闭命中即停，退回原来的"穷举所有组合"测试模式。
TARGET_CHARS = ['仪','怨','梨','府']

# 是否启用命中即停：True 时——某张图 OCR 出的字落在剩余目标池内，立即停止本图
# 后续 取色/容差/角度 组合（省算力），进入下一张；池子全部填满则整轮提前结束。
# 注意：需 TARGET_CHARS 非空且 ddddocr 可用时才真正生效。
EARLY_STOP = True
