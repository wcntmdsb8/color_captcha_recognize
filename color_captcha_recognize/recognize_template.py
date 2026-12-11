"""识别 template.png 里的文字：输出处理后的图片 + 识别文字。

图片特征：近黑底 + 灰色汉字 + 高饱和青/蓝干扰曲线与小圆圈。
处理思路：
    1) HSV 分离：高饱和像素 = 干扰线/圆点，当噪声丢掉；
       低亮度像素 = 黑色背景；剩下的"低饱和 + 中亮度"像素 = 字。
    2) 闭运算补上被干扰线压住的笔画缝隙，连通域过滤碎屑。
    3) 转成 ddddocr 偏好的「白底黑字」并放大。
    4) 中间图落盘到 OUT_DIR，再送 ddddocr 识别。
"""
import base64
import os

import cv2
import numpy as np

try:
    import ddddocr
    HAS_DDDDOCR = True
except Exception:
    HAS_DDDDOCR = False

# ============ 在这里定义路径与参数 ============
B64_PATH = ""                    # 可选：base64 文本文件路径，非空则优先解码它
OUT_DIR = "debug_template"       # 处理后图片的输出目录

SAT_THR = 60                     # 高饱和(干扰线/圆点)阈值
CLOSE_K = 3                      # 闭运算核大小
CLOSE_ITERS = 1                  # 关键：1 次即可，2 次会把孔洞填死
MIN_AREA_RATIO = 0.0002          # 连通域面积小于全图此比例当碎屑
TRIM = True                      # 裁掉多余黑边
PAD = 6                          # 裁剪后补的白边
OUT_HEIGHT = 40                  # 送 OCR 的统一高度，<=0 则不缩放
# ============================================


def imread_unicode(path):
    with open(path, "rb") as f:
        buf = f.read()
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def build_text_mask(img):
    """返回 255=字、0=背景/噪声的掩码。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]

    colored = s > SAT_THR
    vv = v.copy()
    vv[colored] = 0                      # 干扰线不参与阈值估计
    _, otsu = cv2.threshold(vv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = ((otsu > 0) & (~colored)).astype(np.uint8) * 255

    if CLOSE_K > 0 and CLOSE_ITERS > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_K, CLOSE_K))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=CLOSE_ITERS)
    return mask


def drop_small_components(mask):
    """去掉圆点残骸、孤立噪点，保留笔画。"""
    h, w = mask.shape[:2]
    min_area = max(8, int(h * w * MIN_AREA_RATIO))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def trim_and_pad(mask):
    """裁掉四周黑边并补白，让 OCR 输入更紧凑。"""
    if not TRIM:
        return mask
    ys, xs = np.where(mask > 127)
    if len(ys) == 0:
        return mask
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.copyMakeBorder(crop, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)


def to_ocr_image(mask):
    """白底黑字；二值图用 NEAREST 缩放，不产生灰晕。"""
    out = np.full(mask.shape, 255, np.uint8)
    out[mask > 127] = 0
    if OUT_HEIGHT > 0:
        h, w = out.shape[:2]
        nw = max(1, int(round(w * OUT_HEIGHT / float(h))))
        out = cv2.resize(out, (nw, OUT_HEIGHT), interpolation=cv2.INTER_NEAREST)
    return out


def load_source(IMG_PATH):
    if B64_PATH and os.path.exists(B64_PATH):
        with open(B64_PATH, "r", encoding="utf-8") as f:
            data = f.read().strip()
        img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            return img
        print("⚠️ base64 无法解析为图片，回退读取 %s" % IMG_PATH)
    if not os.path.exists(IMG_PATH):
        raise FileNotFoundError("找不到 %s，也没有可用的 B64_PATH" % IMG_PATH)
    return imread_unicode(IMG_PATH)


def main(IMG_PATH):
    os.makedirs(OUT_DIR, exist_ok=True)
    img = load_source(IMG_PATH)
    print("📷 原图尺寸:", img.shape)

    mask = drop_small_components(build_text_mask(img))
    mask = trim_and_pad(mask)
    proc = to_ocr_image(mask)

    black_ratio = float((proc < 128).mean())
    print("🔍 黑字占比 %.3f（正常约 0.08~0.30）" % black_ratio)

    p1 = os.path.join(OUT_DIR, "01_mask.png")
    p2 = os.path.join(OUT_DIR, "02_proc.png")
    imwrite_unicode(p1, mask)
    imwrite_unicode(p2, proc)
    print("💾 处理后的图片：")
    print("   %s" % os.path.abspath(p1))
    print("   %s" % os.path.abspath(p2))

    if not HAS_DDDDOCR:
        print("❌ 未安装 ddddocr，仅输出预处理图。pip install ddddocr 后再试")
        return 1

    ocr = ddddocr.DdddOcr(show_ad=False)
    ok, buf = cv2.imencode(".png", proc)
    print("✅ 识别结果:", ocr.classification(buf.tobytes()) if ok else "")
    return ocr.classification(buf.tobytes()) if ok else ""

def export_target_chars(IMG_PATH):
    """识别 template.png 里的文字，返回 list[str] 作为目标字符池。"""
    txt = main(IMG_PATH)
    if not txt:
        return []
    return list(txt)

if __name__ == "__main__":
    # raise SystemExit(main())
    main()