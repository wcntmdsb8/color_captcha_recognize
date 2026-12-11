"""验证码取色 / 容差 / 旋转角度批量测试主入口。

依赖同目录下的模块：
    config.py        全局配置 + ddddocr 单例
    io_utils.py      中文路径安全的 imread / imwrite
    captcha_download.py  下载验证码底图（函数名 download_captcha）
    labeling.py      交互式标注 label_boxes / load_boxes
    color_extract.py 四种取色算法
    mask_gen.py      generate_ps_mask 抠图
    rotate.py        rotate_image 旋转
    debug_vis.py     clean_debug_dir / build_montage 调试落盘
"""
import os
import time

import cv2

import config
from io_utils import cv_imread, cv_imwrite
from captcha_download import download_captcha
from labeling import label_boxes, load_boxes
from color_extract import (
    get_color_center,
    get_color_edge,
    get_color_kmeans,
    get_color_hsv,
)
from color_captcha_recognize.mask_gen_bak import generate_ps_mask
from rotate import rotate_image
from debug_vis import clean_debug_dir, build_montage


# ====================== 落盘辅助 ======================
def save_png(path, img):
    """中文路径安全保存 PNG，自动创建目录。"""
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    return cv_imwrite(path, img)


# ====================== 单个字符块处理 ======================
def process_one(idx, patch, out_dir):
    """处理一个字符块：取色 -> 抠图 -> 旋转 -> (可选)OCR -> 落盘。

    返回 (命中次数, 保存文件数)。
    """
    colors = {
        "Center": get_color_center(patch),
        "Edge": get_color_edge(patch),
        "KMeans": get_color_kmeans(patch),
        "HSV": get_color_hsv(patch),
    }
    hits = 0
    saved = 0

    # 原始裁剪块
    if config.SAVE_PATCH:
        if save_png(os.path.join(out_dir, f"{idx}_00_patch.png"), patch):
            saved += 1

    for color_name, color_bgr in colors.items():
        for tol in config.TOLERANCE_LIST:
            mask = generate_ps_mask(patch, color_bgr, tol)
            base = f"{idx}_{color_name}_tol{tol}"

            # 未旋转的掩码
            if config.SAVE_ALL_MASKS:
                if save_png(os.path.join(out_dir, f"{base}_01_mask.png"), mask):
                    saved += 1

            montage_items = []
            for angle in config.ANGLE_LIST:
                rotated = rotate_image(mask, angle)

                if config.SAVE_ALL_MASKS:
                    if save_png(os.path.join(out_dir, f"{base}_rot{angle:02d}.png"), rotated):
                        saved += 1

                montage_items.append((f"{color_name} tol{tol} rot{angle}", rotated))

                if not config.HAS_DDDDOCR:
                    continue
                try:
                    ok, buf = cv2.imencode(".png", rotated)
                    if not ok:
                        continue
                    txt = config.ocr.classification(buf.tobytes())
                    if txt:
                        hits += 1
                        print(f"  [{color_name:6s}-Tol{tol:2d}-Rot{angle:2d}°] -> 结果: {txt}")
                        if config.SAVE_HITS:
                            if save_png(os.path.join(out_dir, f"{base}_rot{angle:02d}_hit.png"), rotated):
                                saved += 1
                except Exception as e:
                    print(f"❌ 识别报错: {e}")

            # 5 个旋转角度横向对比图
            if config.SAVE_MONTAGE:
                montage = build_montage(montage_items)
                if montage is not None:
                    if save_png(os.path.join(out_dir, f"{base}_angles.png"), montage):
                        saved += 1

    return hits, saved


# ====================== 主流程 ======================
def run_test():
    print("====== 🚀 验证码：旋转与容差终极测试 ======")

    # 1. 获取原图
    if not os.path.exists(config.IMG_PATH):
        if not download_captcha():
            return 1

    # 2. 获取坐标
    if not os.path.exists(config.BOXES_FILE):
        if not label_boxes():
            return 1

    boxes = load_boxes()
    if not boxes:
        print("❌ 坐标读取失败！")
        return 1

    # 3. 准备输出目录
    out_dir = config.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    if config.CLEAN_DEBUG_DIR:
        removed = clean_debug_dir(out_dir)
        if removed:
            print(f"🧹 已清空旧调试图 {removed} 张")

    # 4. 开始测试
    img = cv_imread(config.IMG_PATH)
    start_time = time.time()

    total_hits = 0
    total_saved = 0

    for idx, (x, y, w, h) in enumerate(boxes):
        patch = img[y:y + h, x:x + w]
        if patch.size == 0:
            continue

        print("\n" + "=" * 50)
        print(f"🎯 正在处理 第 {idx} 个字 (坐标: {x},{y},{w},{h})")
        print("=" * 50)

        hits, saved = process_one(idx, patch, out_dir)
        total_hits += hits
        total_saved += saved
        print(f"📁 第 {idx} 个字：命中 {hits} 次，落盘 {saved} 张图")

    total_time = time.time() - start_time
    print("\n" + "=" * 50)
    print(f"🏁 测试结束！有效识别命中 {total_hits} 次，"
          f"共保存 {total_saved} 张图到 {os.path.abspath(out_dir)}，"
          f"耗时 {total_time:.2f} 秒。")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_test())