# -*- coding: utf-8 -*-
"""全局配置：验证码接口、路径、容差/角度测试范围，以及 ddddocr 单例。"""
import os

# ====================== 接口与路径 ======================
CAPTCHA_URL = "https://uis.zafu.edu.cn/cas/interactiveCaptcha?type=WORD_IMAGE_CLICK"
IMG_PATH = "captcha.png"
BOXES_FILE = "boxes.txt"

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
