import os
import cv2
import numpy as np

# ---------------------- 配置 ----------------------
IMG_PATH = "captcha.png"
BOXES_FILE = "boxes.txt"
OUT_DIR = "char_rgb_sample_out"

# 背景采样与分割
USE_ELLIPSE = True                # 内切椭圆采样背景；宽扁字会自动临时关闭
ELLIPSE_SHRINK = 0.96             # 椭圆收缩系数，避免吃到笔画边缘
BG_MARGIN = 0.14                  # 矩形兜底时边框采样带比例
CORE_KEEP = 0.35                  # 主体色取前景中"最实"的像素比例
MIN_FG, MAX_FG = 0.03, 0.72      # 前景占比合理范围
USE_PURE_COLOR = False            # 是否启用半透明字纯色反解（渐变字开）

# 几何与旋转
SAVE_DEBUG = True
FILL_WITH_BG = True               # 旋转扩幅用背景色填充，避免黑边
MAX_ANGLE = 45.0
TALL_PRIOR = False                # 关闭"汉字高瘦"形状先验

# OCR 仲裁
OCR_ON_MASK = True                # OCR 输入用干净二值掩码（推荐开）
OCR_INVERT = True                 # 黑字白底（ddddocr 更习惯）
USE_DET_CROP = True               # ddddocr 检测后紧裁剪
USE_OCR_ARBITER = True            # 是否启用 OCR 识别
OCR_WEIGHT = 1.0

# 多角度识别角度列表
ANGLE_CANDIDATES = [-45, -30, -15, 0, 15, 30, 45, 90, -90, 180]

# ============ ddddocr 单例 ============
try:
    import ddddocr
    HAS_DDDDOCR = True
except Exception:
    HAS_DDDDOCR = False

_DET = _OCR = None

def get_det():
    global _DET
    if _DET is None and HAS_DDDDOCR:
        _DET = ddddocr.DdddOcr(det=True, show_ad=False)
    return _DET

def get_ocr():
    global _OCR
    if _OCR is None and HAS_DDDDOCR:
        _OCR = ddddocr.DdddOcr(show_ad=False)
    return _OCR

def detect_boxes(img):
    """整图一次性检测，返回 [[x,y,w,h], ...]"""
    if not HAS_DDDDOCR or not USE_DET_CROP:
        return []
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return []
    try:
        poses = get_det().detection(buf.tobytes())
    except Exception as e:
        print("ddddocr 检测失败，回退手动框:", e)
        return []
    out = []
    for p in (poses or []):
        pts = np.array(p, dtype=np.float32).reshape(-1, 2)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        w, h = int(x2 - x1), int(y2 - y1)
        if w > 4 and h > 4:
            out.append([int(x1), int(y1), w, h])
    return out

def match_det(det_boxes, x, y, w, h, pad=4):
    """中心落在手动框内、面积最大的检测框"""
    best, best_area = None, -1
    for (dx, dy, dw, dh) in det_boxes:
        mx, my = dx + dw / 2, dy + dh / 2
        if x - pad <= mx <= x + w + pad and y - pad <= my <= y + h + pad:
            area = dw * dh
            if area > best_area:
                best, best_area = (dx, dy, dw, dh), area
    return best

# ---------------------- 基础工具 ----------------------
def to_bgr3(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def auto_ellipse(h, w):
    """特别扁/特别长的字自动关椭圆，避免切笔画"""
    if not USE_ELLIPSE:
        return False
    ratio = max(h, w) / max(1, min(h, w))
    return ratio < 1.9  # 比例超过 1.9 认为是扁字/长字，不用椭圆

def region_mask(h, w, shrink=ELLIPSE_SHRINK, enable=True):
    if not enable:
        return np.ones((h, w), np.uint8) * 255
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2),
                (max(1, int(w / 2 * shrink)), max(1, int(h / 2 * shrink))),
                0, 0, 360, 255, -1)
    return m

def estimate_bg(patch, region=None):
    """估计背景色：优先椭圆外环，兜底矩形四边中段"""
    h, w = patch.shape[:2]
    if region is not None:
        ring = patch[region == 0]
        if len(ring) >= 32:
            return np.median(ring, axis=0)
    m = max(2, int(min(h, w) * BG_MARGIN))
    x0, x1 = int(w * 0.2), max(int(w * 0.2) + 1, int(w * 0.8))
    y0, y1 = int(h * 0.2), max(int(h * 0.2) + 1, int(h * 0.8))
    ring = np.concatenate([
        patch[:m, x0:x1].reshape(-1, 3),
        patch[-m:, x0:x1].reshape(-1, 3),
        patch[y0:y1, :m].reshape(-1, 3),
        patch[y0:y1, -m:].reshape(-1, 3),
    ])
    return np.median(ring, axis=0)

def bg_is_vivid(bg_bgr):
    hsv = cv2.cvtColor(np.uint8([[bg_bgr.astype(np.uint8)]]), cv2.COLOR_BGR2HSV)[0, 0]
    return int(hsv[1]) > 110 and int(hsv[2]) > 110

# ---------------------- 前景掩码 ----------------------
def fg_mask(patch, bg, region=None):
    """Lab 颜色距离 + Otsu 二值化"""
    h, w = patch.shape[:2]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab).astype(np.float32)
    bg_lab = cv2.cvtColor(np.uint8([[bg.astype(np.uint8)]]),
                          cv2.COLOR_BGR2Lab)[0, 0].astype(np.float32)
    d = np.linalg.norm(lab - bg_lab, axis=2)
    if region is not None:
        d = np.where(region > 0, d, 0.0)

    dmin, dmax = float(d.min()), float(d.max())
    if dmax - dmin < 1e-3:
        return np.zeros((h, w), np.uint8), d

    d8 = ((d - dmin) / (dmax - dmin) * 255).astype(np.uint8)
    thr, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ratio = float((mask > 0).mean())
    if not (MIN_FG <= ratio <= MAX_FG):
        mask = (d > max(12.0, float(thr) * 0.6)).astype(np.uint8) * 255
        if region is not None:
            mask[region == 0] = 0
    return mask, d

def sanity_check(mask):
    ratio = float((mask > 0).mean())
    if not (MIN_FG < ratio < MAX_FG):
        return False, ratio, 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return False, ratio, 0.0
    biggest = float(stats[1:, cv2.CC_STAT_AREA].max()) / mask.size
    return biggest > 0.01, ratio, biggest

def touches_boundary(mask, region, tol=3):
    if region is None:
        return False
    if mask.shape[:2] != region.shape[:2]:
        return False
    inner = region - cv2.erode(region, np.ones((5, 5), np.uint8))
    return bool(((mask > 0) & (inner > 0)).any())

# ---------------------- 主体色 ----------------------
def main_color(patch, mask, d=None, keep_top=CORE_KEEP):
    fg = mask > 0
    if int(fg.sum()) < 8:
        return None
    if d is not None:
        dd = d[fg]
        cut = float(np.quantile(dd, 1 - keep_top))
        core = patch[fg][dd >= cut]
    else:
        core = patch[fg]
    if len(core) < 4:
        core = patch[fg]
    med = np.median(core, axis=0)
    idx = int(np.argmin(np.linalg.norm(core - med, axis=1)))
    return tuple(int(v) for v in core[idx])

def unmix_pure_color(patch, mask, bg):
    fg = patch[mask > 0].reshape(-1, 3).astype(np.float32)
    if len(fg) < 16:
        return None
    v = fg - bg.astype(np.float32)
    try:
        _, _, vt = np.linalg.svd(v, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    t = v @ vt[0]
    F = bg.astype(np.float32) + float(np.quantile(t, 0.98)) * vt[0]
    return np.clip(F, 0, 255).astype(np.uint8)

def loose_hsv_mask(patch):
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 30, 30], np.uint8)
    upper = np.array([180, 255, 255], np.uint8)
    return cv2.inRange(hsv, lower, upper)

# ============ 角度估计与旋转 ============
def angle_from_mask(mask):
    pts = cv2.findNonZero(mask)
    if pts is None or len(pts) < 16:
        return 0.0
    rect = cv2.minAreaRect(pts.reshape(-1, 2).astype(np.float32))
    (_, _), (rw, rh), a = rect
    if rw <= 1 or rh <= 1:
        return 0.0
    while a > MAX_ANGLE:
        a -= 90.0
    while a < -MAX_ANGLE:
        a += 90.0
    return float(a)

def adaptive_kernel(h):
    k = max(2, int(round(h / 70)))
    k = min(k, 4)
    return np.ones((k, k), np.uint8)

def rotate_pair(patch, mask, angle, fill_bgr=(0, 0, 0)):
    h, w = patch.shape[:2]
    if abs(angle) < 1e-3:
        return patch, mask
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    newW = int(h * sin_a + w * cos_a)
    newH = int(h * cos_a + w * sin_a)
    M[0, 2] += newW / 2 - w / 2
    M[1, 2] += newH / 2 - h / 2
    p = cv2.warpAffine(patch, M, (newW, newH),
                       flags=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_CONSTANT,
                       borderValue=fill_bgr)
    m = cv2.warpAffine(mask, M, (newW, newH),
                       flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
    return p, m

def tight_crop(patch, mask, margin=2):
    nz = cv2.findNonZero(mask)
    if nz is None:
        return patch, mask
    x, y, w, h = cv2.boundingRect(nz)
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(patch.shape[1], x + w + margin)
    y1 = min(patch.shape[0], y + h + margin)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return patch, mask
    return patch[y0:y1, x0:x1], mask[y0:y1, x0:x1]

# ============ OCR 工具 ============
def ocr_img(mask=None, patch=None):
    if OCR_ON_MASK and mask is not None:
        m = (255 - mask) if OCR_INVERT else mask
        return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return patch if patch is not None else (
        cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask is not None else None)

def ocr_confidence(mask=None, patch=None):
    if not HAS_DDDDOCR or not USE_OCR_ARBITER:
        return 0.0
    img = ocr_img(mask=mask, patch=patch)
    if img is None:
        return 0.0
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return 0.0
    try:
        res = get_ocr().classification(buf.tobytes(), probability=True)
        if isinstance(res, dict) and res.get("probability"):
            return float(max(res["probability"]))
        return 0.0
    except Exception:
        return 0.0

# ============ 单角度识别 + 批量多角度识别 ============
def ocr_one(patch, mask, angle, fill_bgr):
    """单个角度：旋转 -> 紧裁 -> OCR识别，返回 (角度, 识别文字, 置信度)"""
    p, m = rotate_pair(patch, mask, angle, fill_bgr)
    p, m = tight_crop(p, m)
    if m.size == 0 or min(m.shape) < 4:
        return {"angle": angle, "text": None, "conf": 0.0}
    conf = ocr_confidence(mask=m)
    if not HAS_DDDDOCR:
        txt = None
    else:
        img_ocr = ocr_img(mask=m)
        ok, buf = cv2.imencode(".png", img_ocr)
        txt = get_ocr().classification(buf.tobytes()) if ok else None
    return {"angle": angle, "text": txt, "conf": conf}


def batch_rotate_recognize(patch, mask, fill_bgr):
    """遍历所有候选角度，返回按置信度降序的结果列表"""
    res_list = []
    for a in ANGLE_CANDIDATES:
        res_list.append(ocr_one(patch, mask, a, fill_bgr))
    res_list.sort(key=lambda x: x["conf"], reverse=True)
    return res_list

# ---------------------- 单字符处理主流程 ----------------------
def process_single_char(patch, out_dir, idx, det_boxes, box):
    patch = to_bgr3(patch)
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        print(f"[{idx}] 尺寸过小，跳过")
        return None, []

    # 扁字自动关椭圆
    use_ell = auto_ellipse(h, w)
    region = region_mask(h, w, enable=use_ell)
    bg = estimate_bg(patch, region)

    # 主分割：Lab 距离 + Otsu
    mask, d = fg_mask(patch, bg, region)
    ok, ratio, _ = sanity_check(mask)
    main = main_color(patch, mask, d) if ok else None

    if not ok:
        # 鲜艳背景兜底：灰度 Otsu
        if bg_is_vivid(bg):
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            _, m2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if (m2 > 0).mean() > 0.5:
                m2 = 255 - m2
            if region is not None:
                m2[region == 0] = 0
            ok2, ratio2, _ = sanity_check(m2)
            if ok2:
                mask, ok, ratio = m2, True, ratio2
                # 灰度分支独立取主色，不依赖旧 d
                main = main_color(patch, mask, d=None)
                if SAVE_DEBUG:
                    print(f"[{idx}] 鲜艳背景 -> 灰度Otsu 救回，前景={ratio:.3f}")

        if not ok:
            # 最终兜底：宽松 HSV
            if SAVE_DEBUG:
                print(f"[{idx}] 自检失败(占比={ratio:.3f})，回退宽松HSV")
            mask = loose_hsv_mask(patch)
            if region is not None:
                mask[region == 0] = 0
            ok, ratio, _ = sanity_check(mask)
            main = main_color(patch, mask, d=None) if ok else None

    # 可选：纯色反解（渐变/半透明字）
    if USE_PURE_COLOR and ok and main is not None:
        pure = unmix_pure_color(patch, mask, bg)
        if pure is not None:
            main = tuple(int(v) for v in pure)

    if SAVE_DEBUG:
        cv2.imwrite(f"{out_dir}/{idx:02d}_02_dynamic_mask.png", mask)

    # 贴边警告（必须在原始 patch 尺寸下判断）
    warn = "，警告:前景贴边可能被切" if touches_boundary(mask, region) else ""

    # 自适应形态学去噪
    kernel = adaptive_kernel(h)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if SAVE_DEBUG:
        cv2.imwrite(f"{out_dir}/{idx:02d}_03_denoise.png", mask)

    # ddddocr 紧裁剪
    x, y, bw, bh = box
    det = match_det(det_boxes, x, y, bw, bh)
    if det is not None:
        dx = max(0, det[0] - x)
        dy = max(0, det[1] - y)
        dw = min(bw - dx, det[2])
        dh = min(bh - dy, det[3])
        if dw >= 8 and dh >= 8:
            patch = patch[dy:dy + dh, dx:dx + dw]
            mask = mask[dy:dy + dh, dx:dx + dw]

    # 多角度批量识别
    fill = tuple(int(v) for v in bg) if FILL_WITH_BG else (0, 0, 0)
    rec_result_list = batch_rotate_recognize(patch, mask, fill)

    if SAVE_DEBUG:
        # 保存置信度最高的角度对应的掩码和彩色图
        best = rec_result_list[0]
        p_best, m_best = rotate_pair(patch, mask, best["angle"], fill)
        p_best, m_best = tight_crop(p_best, m_best)
        cv2.imwrite(f"{out_dir}/{idx:02d}_04_best_mask.png", m_best)
        cv2.imwrite(f"{out_dir}/{idx:02d}_04_best_color.png", p_best)
        cv2.imwrite(f"{out_dir}/{idx:02d}_04_ocr_input.png", ocr_img(mask=m_best))

    rgb = tuple(int(v) for v in main[::-1]) if main else None
    print(f"[{idx}] 主体RGB={rgb} 多角度识别结果：")
    for item in rec_result_list:
        print(f"    angle:{item['angle']:>4}° | text:{item['text']!r} | conf:{item['conf']:.3f}")
    if warn:
        print(warn.strip())

    return mask, rec_result_list

# ---------------------- 主入口 ----------------------
def load_boxes(txt_path):
    boxes = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            arr = list(map(int, line.split(",")))[:4]
            if len(arr) == 4:
                boxes.append(arr)
    return boxes

if __name__ == "__main__":
    if not os.path.exists(BOXES_FILE):
        print(f"找不到 {BOXES_FILE}！请先运行标注脚本")
        exit()
    img = cv2.imread(IMG_PATH)
    if img is None:
        print("图片读取失败")
        exit()
    boxes = load_boxes(BOXES_FILE)
    if not boxes:
        print("boxes.txt 为空")
        exit()

    os.makedirs(OUT_DIR, exist_ok=True)
    det_boxes = detect_boxes(img)
    print(f"ddddocr 检测到 {len(det_boxes)} 个框")

    all_results = []
    for idx, (x, y, w, h) in enumerate(boxes):
        _, rec_list = process_single_char(
            img[y:y + h, x:x + w], OUT_DIR, idx, det_boxes, (x, y, w, h)
        )
        all_results.append(rec_list)

    print("\n===== 全部字符识别结果汇总 =====")
    for i, res in enumerate(all_results):
        texts = [item["text"] for item in res if item["text"] is not None]
        print(f"第{i}位候选文字：{texts}")

    print(f"\n全部处理完成，输出目录：{OUT_DIR}")
