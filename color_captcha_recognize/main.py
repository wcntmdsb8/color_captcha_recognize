"""验证码取色 / 容差 / 旋转角度批量测试主入口（含命中即停 + 提前完成）。

依赖同目录下的模块：
    config.py        全局配置 + ddddocr 单例 + TARGET_CHARS/EARLY_STOP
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
from collections import Counter
import config as CONFIG
import cv2
from recognize_template import export_target_chars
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
from mask_gen import generate_ps_mask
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
def process_one(idx, patch, out_dir, remaining=None):
    """处理一个字符块：取色 -> 抠图 -> 旋转 -> (可选)OCR -> 落盘。

    参数 remaining：
        None         -> 穷举模式：遍历所有组合，累计统计所有非空命中。
        Counter(...) -> 早停模式：一旦 OCR 出的字落在剩余目标池内，
                        立即停止本图后续组合并返回该字（命中即停）。

    返回 (hit_char, hits, saved)：
        hit_char  早停模式下命中的目标字符，否则 None
        hits      本图累计的有效（非空）识别次数
        saved     本图保存的文件数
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
                        # 命中图先存下来（无论是否目标字，方便肉眼核对）
                        if config.SAVE_HITS:
                            if save_png(os.path.join(out_dir, f"{base}_rot{angle:02d}_hit.png"), rotated):
                                saved += 1

                        # 早停判断：识别结果落在"剩余目标池"里 -> 命中即停
                        if remaining is not None:
                            # 遍历剩余待命中的字符，看OCR结果txt是否包含该目标字
                            hit_target = None
                            for char_key, cnt in list(remaining.items()):
                                if cnt > 0 and char_key in txt:
                                    hit_target = char_key
                                    break
                            if hit_target is not None:
                                print(f"  ✅ [{color_name:6s}-Tol{tol:2d}-Rot{angle:2d}°] "
                                    f"OCR输出「{txt}」，匹配目标「{hit_target}」，提前结束本图识别")
                                # 返回【真正的目标字符】，而不是原始带噪声的txt！！！重要
                                return hit_target, 1, saved


                        # 非目标的有效识别：仅计数，继续找目标
                        hits += 1
                        if config.DEBUG_PRINT:
                            print(f"  [{color_name:6s}-Tol{tol:2d}-Rot{angle:2d}°] -> 结果: {txt}")
                except Exception as e:
                    print(f"❌ 识别报错: {e}")

            # 5 个旋转角度横向对比图
            if config.SAVE_MONTAGE:
                montage = build_montage(montage_items)
                if montage is not None:
                    if save_png(os.path.join(out_dir, f"{base}_angles.png"), montage):
                        saved += 1

    return None, hits, saved


# ====================== 主流程 ======================
def run_test():
    print("====== 🚀 验证码：旋转与容差终极测试 ======")

    # 1. 获取原图
    if config.EVERY_RUN_DOWNLOAD: # EVERY_RUN_DOWNLOAD为True时，每次运行都下载验证码图片
        download_captcha()  

    elif not config.EVERY_RUN_DOWNLOAD: # EVERY_RUN_DOWNLOAD为False时，使用本地已有的验证码图片(测试), 没有再下载
        config.TARGET_CHARS = export_target_chars(config.TAR_PATH)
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

    # 4. 解析目标字符池，决定是否启用命中即停
    target_chars = getattr(config, "TARGET_CHARS", None)
    early = bool(getattr(config, "EARLY_STOP", False)) and bool(target_chars) and config.HAS_DDDDOCR
    remaining = Counter(target_chars) if early else None
    if early:
        print(f"🎯 目标字符池: {''.join(target_chars)}"
              f"（共 {len(target_chars)} 个；命中即停，全部命中后提前结束）")
    elif getattr(config, "EARLY_STOP", False) and target_chars and not config.HAS_DDDDOCR:
        print("⚠️ 已设 TARGET_CHARS 但 ddddocr 不可用，命中即停不生效")

    # 5. 开始测试
    img = cv_imread(config.IMG_PATH)
    start_time = time.time()

    total_hits = 0
    total_saved = 0
    matched = []          # 按图序记录命中的目标字
    processed = 0         # 实际处理的图片数
    finished_early = False

    for idx, (x, y, w, h) in enumerate(boxes):
        patch = img[y:y + h, x:x + w]
        if patch.size == 0:
            continue
        processed += 1

        print("\n" + "=" * 50)
        print(f"🎯 正在处理 第 {idx} 个字 (坐标: {x},{y},{w},{h})")
        print("=" * 50)

        hit_char, hits, saved = process_one(idx, patch, out_dir, remaining)
        total_hits += hits
        total_saved += saved

        if hit_char is not None:
            matched.append(hit_char)
            remaining[hit_char] -= 1
            if remaining[hit_char] <= 0:
                del remaining[hit_char]
            rest = ''.join(sorted(remaining)) if remaining else '无'
            print(f"📁 第 {idx} 个字命中目标「{hit_char}」，剩余待认: {rest}，落盘 {saved} 张图")
            CONFIG.click.append(idx)
        else:
            print(f"📁 第 {idx} 个字：命中 {hits} 次（无目标字），落盘 {saved} 张图")

        # 全部目标已填满 -> 后面图片不再识别
        if early and not remaining:
            print("🎉 全部目标已命中，跳过剩余图片，提前结束。")
            finished_early = True
            break

    total_time = time.time() - start_time
    print("\n" + "=" * 50)
    if early:
        status = "✅ 全部命中" if finished_early else f"未齐，仍缺: {''.join(sorted(remaining))}"
        print(f"🏁 目标进度：已命中 {len(matched)}/{len(target_chars)} -> {''.join(matched)}（{status}）")
    print(f"🏁 测试结束！共处理 {processed} 张图，有效识别命中 {total_hits} 次，"
          f"保存 {total_saved} 张图到 {os.path.abspath(out_dir)}，耗时 {total_time:.2f} 秒。")
    print("=" * 50)
    print(CONFIG.click)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_test())
    
