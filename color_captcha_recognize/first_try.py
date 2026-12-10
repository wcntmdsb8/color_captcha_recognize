
import os
import cv2
import numpy as np

# ---------------------- 配置 ----------------------
IMG_PATH = "captcha.png"
BOXES_FILE = "boxes.txt"
OUT_DIR = "char_rgb_sample_out"

USE_ELLIPSE = False        # 内切椭圆（旋转不变，背景占比稳定）；宽字(一/二/三/广/皿)贴边报警时单独设 False
ELLIPSE_SHRINK = 0.96     # 椭圆收缩，避免吃到笔画边缘
BG_MARGIN = 0.14          # 矩形兜底模式下，边框采样带宽度比例
CORE_KEEP = 0.35          # 主体色取"最实"的前景像素比例（0.25~0.45）
MIN_FG, MAX_FG = 0.03, 0.60
SAVE_DEBUG = True
FILL_WITH_BG = True       # 旋转扩画幅时用背景色填充，避免黑边被 OCR 当成内容
OCR_ON_MASK = True      # 几何与 OCR 置信度全部在干净二值掩码上做(不依赖彩色图)；True=送 ddddocr 黑白图
OCR_INVERT = True       # True=输出"黑字白底"再送 ddddocr(多数模型按暗字亮底训练，更稳)；False=保持白字黑底

# ============ A. ddddocr 单例与检测（整图只跑一次） ============
try:
    import ddddocr
    HAS_DDDDOCR = True
except Exception:
    HAS_DDDDOCR = False

USE_DET_CROP = True       # 用 ddddocr 紧裁剪
USE_OCR_ARBITER = True    # 用识别置信度仲裁 90°（躺倒字置信度低，是定方向最强的信号，务必开）
TALL_PRIOR = False        # 关闭"汉字高瘦"形状先验，避免 一/二/三/工 被带偏翻反
OCR_WEIGHT = 1.0          # 置信度权重
MAX_ANGLE = 45.0

_DET = _OCR = None

def get_det():
    global _DET
    if _DET is None:
        _DET = ddddocr.DdddOcr(det=True, show_ad=False)
    return _DET

def get_ocr():
    global _OCR
    if _OCR is None:
        _OCR = ddddocr.DdddOcr(show_ad=False)
    return _OCR

def detect_boxes(img):
    """返回 [[x,y,w,h], ...]；兼容 [x1,y1,x2,y2] 与四点两种返回格式"""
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
        if pts.shape[0] == 2:
            x1, y1, x2, y2 = pts.ravel()
        else:
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
        out.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
    return out

def match_det(det_boxes, x, y, w, h, pad=4):
    """中心落在手动框内、面积最大的检测框"""
    best, best_area = None, -1
    for (dx, dy, dw, dh) in det_boxes:
        mx, my = dx + dw / 2, dy + dh / 2
        if x - pad <= mx <= x + w + pad and y - pad <= my <= y + h + pad:
            if dw * dh > best_area:
                best, best_area = (dx, dy, dw, dh), dw * dh
    return best


# ---------------------- 基础工具 ----------------------
def to_bgr3(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def region_mask(h, w, shrink=ELLIPSE_SHRINK):
    """内切椭圆（对旋转不敏感）；USE_ELLIPSE=False 时退化为全矩形"""
    if not USE_ELLIPSE:
        return np.ones((h, w), np.uint8) * 255
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2),
                (max(1, int(w / 2 * shrink)), max(1, int(h / 2 * shrink))),
                0, 0, 360, 255, -1)
    return m


def estimate_bg(patch, region=None):
    """背景色估计：优先用椭圆外(矩形四角)像素，兜底用矩形四边中段中位数"""
    h, w = patch.shape[:2]
    if region is not None and USE_ELLIPSE:
        ring = patch[region == 0]
        if len(ring) >= 32:
            return np.median(ring, axis=0)
    m = max(2, int(min(h, w) * BG_MARGIN))
    x0, x1 = int(w * 0.2), max(int(w * 0.2) + 1, int(w * 0.8))
    y0, y1 = int(h * 0.2), max(int(h * 0.2) + 1, int(h * 0.8))
    ring = np.concatenate([
        patch[:m, x0:x1].reshape(-1, 3), patch[-m:, x0:x1].reshape(-1, 3),
        patch[y0:y1, :m].reshape(-1, 3), patch[y0:y1, -m:].reshape(-1, 3),
    ])
    return np.median(ring, axis=0)


def bg_is_vivid(bg_bgr):
    """鲜艳背景（高饱和高亮度）会让 Lab 距离把大片背景判成前景"""
    hsv = cv2.cvtColor(np.uint8([[bg_bgr.astype(np.uint8)]]), cv2.COLOR_BGR2HSV)[0, 0]
    return int(hsv[1]) > 110 and int(hsv[2]) > 110


# ---------------------- 前景掩码 ----------------------
def fg_mask(patch, bg, region=None):
    """到背景色的 Lab 距离 + Otsu，替代手写 HSV 阈值"""
    h, w = patch.shape[:2]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab).astype(np.float32)
    bg_lab = cv2.cvtColor(np.uint8([[bg.astype(np.uint8)]]),
                          cv2.COLOR_BGR2Lab)[0, 0].astype(np.float32)
    d = np.linalg.norm(lab - bg_lab, axis=2)
    if region is not None:
        d = np.where(region > 0, d, 0.0)

    dmin, dmax = float(d.min()), float(d.max())
    if dmax - dmin < 1e-3:                       # 整块同色，无法分割
        return np.zeros((h, w), np.uint8), d

    d8 = ((d - dmin) / (dmax - dmin) * 255).astype(np.uint8)
    thr, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ratio = float((mask > 0).mean())
    if not (MIN_FG <= ratio <= MAX_FG):          # 判反/判空 -> 保守阈值兜底
        mask = (d > max(12.0, float(thr) * 0.6)).astype(np.uint8) * 255
        if region is not None:
            mask[region == 0] = 0
    return mask, d


def sanity_check(mask, min_ratio=MIN_FG, max_ratio=MAX_FG):
    """前景占比 + 最大连通块面积双重自检"""
    ratio = float((mask > 0).mean())
    if not (min_ratio < ratio < max_ratio):
        return False, ratio, 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return False, ratio, 0.0
    biggest = float(stats[1:, cv2.CC_STAT_AREA].max()) / mask.size
    return biggest > 0.01, ratio, biggest


def touches_boundary(mask, region):
    """前景贴到椭圆边界 -> 字可能被切，需要放大框或改用矩形
    注意：必须在 mask 与 region 同尺寸（原始 patch 尺寸）时调用"""
    if region is None or not USE_ELLIPSE:
        return False
    if mask.shape[:2] != region.shape[:2]:   # 尺寸不一致（已裁剪/旋转后）直接跳过，防广播崩
        return False
    inner = region - cv2.erode(region, np.ones((5, 5), np.uint8))
    return bool(((mask > 0) & (inner > 0)).any())


# ---------------------- 主体色 ----------------------
def main_color(patch, mask, d, keep_top=CORE_KEEP):
    """只取离背景最远的那部分前景（笔画核心），返回真实存在的像素色 BGR"""
    fg = mask > 0
    if int(fg.sum()) < 8:
        return None
    dd = d[fg]
    cut = float(np.quantile(dd, 1 - keep_top))
    core = patch[fg][dd >= cut]
    if len(core) < 4:
        core = patch[fg]
    med = np.median(core, axis=0)
    idx = int(np.argmin(np.linalg.norm(core - med, axis=1)))
    return tuple(int(v) for v in core[idx])


def unmix_pure_color(patch, mask, bg):
    """半透明/渐变字：沿 背景->像素 主方向外推，反解更纯的字色（可选）"""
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
    """最终兜底：沿用你原来的宽松 HSV 范围"""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lower, upper = np.array([0, 30, 30], np.uint8), np.array([180, 255, 255], np.uint8)
    return cv2.inRange(hsv, lower, upper)


# ============ B. 角度估计与旋转（扩画幅防切字） ============
def angle_from_mask(mask):
    """全部前景点做 minAreaRect，归一化到 [-45,45]"""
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

def rotate_pair(patch, mask, angle, fill_bgr=(0, 0, 0)):
    """扩画幅旋转：按旋转后外接尺寸开新画布，避免贴边笔画被推出画布（切字根因）"""
    h, w = patch.shape[:2]
    if abs(angle) < 1e-3:
        return patch, mask
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    newW, newH = int(h * sin + w * cos), int(h * cos + w * sin)   # 旋转后外接框
    M[0, 2] += newW / 2 - w / 2
    M[1, 2] += newH / 2 - h / 2
    p = cv2.warpAffine(patch, M, (newW, newH), flags=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=fill_bgr)
    m = cv2.warpAffine(mask, M, (newW, newH), flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return p, m

def tight_crop(patch, mask, margin=2):
    nz = cv2.findNonZero(mask)
    if nz is None:
        return patch, mask
    x, y, w, h = cv2.boundingRect(nz)
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(patch.shape[1], x + w + margin), min(patch.shape[0], y + h + margin)
    return patch[y0:y1, x0:x1], mask[y0:y1, x0:x1]


# ============ C. 90 度歧义：候选收缩 + OCR 置信度仲裁 ============
def ocr_img(mask=None, patch=None):
    """构造喂给 ddddocr 的图：默认用干净二值掩码(不依赖彩色)，可选反转成黑字白底"""
    if OCR_ON_MASK and mask is not None:
        m = (255 - mask) if OCR_INVERT else mask
        return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return patch if patch is not None else (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask is not None else None)


def ocr_confidence(mask=None, patch=None):
    """置信度默认在干净二值掩码上算 -> 鲜艳背景再也污染不到 OCR 这条链路"""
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
        p = res.get("probability") if isinstance(res, dict) else None
        return float(max(p)) if p else 0.0
    except Exception:
        return 0.0

def clipped(mask, tol=1):
    m = mask > 0
    return bool(m[:tol].any() or m[-tol:].any() or m[:, :tol].any() or m[:, -tol:].any())

def ocr_one(patch, mask, angle, fill_bgr):
    p, m = rotate_pair(patch, mask, angle, fill_bgr)
    p, m = tight_crop(p, m)
    if m.size == 0 or min(m.shape) < 4:
        return angle, None, 0.0
    img_ocr = ocr_img(mask=m)
    conf = ocr_confidence(mask=m)
    if not HAS_DDDDOCR:
        txt = None
    else:
        ok, buf = cv2.imencode(".png", img_ocr)
        txt = get_ocr().classification(buf.tobytes()) if ok else None
    return angle, txt, conf


def batch_rotate_recognize(patch, mask, fill_bgr):
    angle_candidates = [-45, -30, -15, 0, 15, 30, 45, 90, -90, 180]
    res_list = []
    for a in angle_candidates:
        a, txt, conf = ocr_one(patch, mask, a, fill_bgr)
        res_list.append({"angle": a, "text": txt, "conf": conf})
    res_list.sort(key=lambda x: x["conf"], reverse=True)
    return res_list


# ---------------------- 单字符处理 ----------------------
def process_single_char(patch, out_dir, idx, det_boxes, box):
    patch = to_bgr3(patch)
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        print(f"[{idx}] 尺寸过小，跳过"); return None
    if SAVE_DEBUG:
        cv2.imwrite(f"{out_dir}/{idx:02d}_01_patch.png", patch)

    region = region_mask(h, w)
    bg = estimate_bg(patch, region)
    mask, d = fg_mask(patch, bg, region)
    ok, ratio, _ = sanity_check(mask)
    main = main_color(patch, mask, d) if ok else None

    if not ok:
        # 鲜艳背景 -> 改用不依赖背景色的灰度 Otsu 救回
        if bg_is_vivid(bg):
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            _, m2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if (m2 > 0).mean() > 0.5:            # 亮像素占多数 -> 亮的是背景，反转
                m2 = 255 - m2
            if region is not None:
                m2[region == 0] = 0
            ok2, ratio2, _ = sanity_check(m2)
            if ok2:
                mask, ok, ratio = m2, True, ratio2
                main = main_color(patch, mask, d)
                print(f"[{idx}] 鲜艳背景 -> 灰度Otsu 救回，前景={ratio:.3f}")
        if not ok:                               # Otsu 也不行才落到宽松 HSV
            print(f"[{idx}] 自检失败(占比={ratio:.3f})，回退宽松HSV")
            mask = loose_hsv_mask(patch)
            if region is not None:
                mask[region == 0] = 0
            ok, ratio, _ = sanity_check(mask)
            main = main_color(patch, mask, d) if ok else None

    if SAVE_DEBUG:
        cv2.imwrite(f"{out_dir}/{idx:02d}_02_dynamic_mask.png", mask)

    # 贴边检测必须在原始尺寸下做（此时 mask 与 region 同尺寸，裁剪/旋转后做无意义且会崩）
    warn = "，警告:前景贴边可能被切" if touches_boundary(mask, region) else ""

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel),
                            cv2.MORPH_CLOSE, kernel)
    if SAVE_DEBUG:
        cv2.imwrite(f"{out_dir}/{idx:02d}_03_denoise.png", mask)

    # ddddocr 紧裁剪（相对坐标）；裁剪后再别调 main_color，尺寸会不符
    x, y, bw, bh = box
    det = match_det(det_boxes, x, y, bw, bh)
    if det is not None:
        dx, dy, dw, dh = det[0] - x, det[1] - y, det[2], det[3]
        dx, dy = max(0, dx), max(0, dy)
        dw, dh = min(bw - dx, dw), min(bh - dy, dh)
        if dw >= 8 and dh >= 8:
            patch, mask = patch[dy:dy + dh, dx:dx + dw], mask[dy:dy + dh, dx:dx + dw]

    fill = tuple(int(v) for v in bg) if FILL_WITH_BG else (0, 0, 0)
    rec_result_list = batch_rotate_recognize(patch, mask, fill)
    print(f"[{idx}] 多角度识别列表：")
    a = []
    for item in rec_result_list:
        # print(f"  angle:{item['angle']:>4} | text:{item['text']!r} | conf:{item['conf']:.3f}")
        a.append(item['text'])
    print(a)

    # 送 ddddocr 的是扶正后的干净二值掩码(彩色 patch 仅用于估背景/主体色与调试对比)
    ocr_in = ocr_img(mask=mask)
    if SAVE_DEBUG:
        cv2.imwrite(f"{out_dir}/{idx:02d}_04_rotated.png", mask)
        cv2.imwrite(f"{out_dir}/{idx:02d}_04_ocr_input.png", ocr_in)   # ddddocr 真正吃到的图
        cv2.imwrite(f"{out_dir}/{idx:02d}_04_rotated_color.png", patch)

    rgb = tuple(int(v) for v in main[::-1]) if main else None
    # print(f"[{idx}] 主体RGB={rgb} 角度={angle:.1f} 候选(角度,分,填充)={table}{warn}")
    return mask


# ---------------------- 主流程 ----------------------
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

    os.makedirs(OUT_DIR, exist_ok=True)          # 建目录必须在处理之前
    det_boxes = detect_boxes(img)
    print(f"ddddocr 检测到 {len(det_boxes)} 个框")
    for idx, (x, y, w, h) in enumerate(boxes):
        up_mask = process_single_char(
            img[y : y + h, x : x + w], OUT_DIR, idx, det_boxes, (x, y, w, h)
        )
    print(f"\n全部处理完成，输出目录：{OUT_DIR}")