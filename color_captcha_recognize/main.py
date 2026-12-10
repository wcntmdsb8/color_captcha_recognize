import os
import cv2
import numpy as np
import requests
import base64
import json
from collections import Counter

# ====================== 配置区 ======================
# 验证码接口地址（根据实际接口修改）
CAPTCHA_URL = "https://uis.zafu.edu.cn/cas/interactiveCaptcha?type=WORD_IMAGE_CLICK"
# 本地文件路径
IMG_PATH = "captcha.png"
BOXES_FILE = "boxes.txt"

# 第一套识别参数（对应 first_try）
FIRST_CONFIG = {
    "USE_ELLIPSE": False,
    "ELLIPSE_SHRINK": 0.96,
    "BG_MARGIN": 0.14,
    "CORE_KEEP": 0.35,
    "MIN_FG": 0.03,
    "MAX_FG": 0.60,
    "USE_PURE_COLOR": False,
    "FILL_WITH_BG": True,
    "MAX_ANGLE": 45.0,
    "OCR_ON_MASK": True,
    "OCR_INVERT": True,
    "USE_DET_CROP": True,
    "ANGLE_CANDIDATES": [-45, -30, -15, 0, 15, 30, 45, 90, -90, 180],
    "OUT_DIR": "result_first",
    "SAVE_DEBUG": True,
}

# 第二套识别参数（对应 second_try）
SECOND_CONFIG = {
    "USE_ELLIPSE": True,
    "ELLIPSE_SHRINK": 0.96,
    "BG_MARGIN": 0.14,
    "CORE_KEEP": 0.35,
    "MIN_FG": 0.03,
    "MAX_FG": 0.72,
    "USE_PURE_COLOR": False,
    "FILL_WITH_BG": True,
    "MAX_ANGLE": 45.0,
    "OCR_ON_MASK": True,
    "OCR_INVERT": True,
    "USE_DET_CROP": True,
    "ANGLE_CANDIDATES": [-45, -30, -15, 0, 15, 30, 45, 90, -90, 180],
    "OUT_DIR": "result_second",
    "SAVE_DEBUG": True,
}
# ==================================================

# ================= ddddocr 全局单例 =================
try:
    import ddddocr
    HAS_DDDDOCR = True
    _det_instance = None
    _ocr_instance = None

    def get_det():
        global _det_instance
        if _det_instance is None:
            _det_instance = ddddocr.DdddOcr(det=True, show_ad=False)
        return _det_instance

    def get_ocr():
        global _ocr_instance
        if _ocr_instance is None:
            _ocr_instance = ddddocr.DdddOcr(show_ad=False)
        return _ocr_instance
except ImportError:
    HAS_DDDDOCR = False
# ==================================================


# ================= 1. 下载验证码 =================
def download_captcha():
    """下载验证码图片并保存到本地"""
    try:
        res = requests.get(CAPTCHA_URL, timeout=10)
        res.raise_for_status()
        res_json = res.json()

        # 解析背景图 base64（接口字段不同可在此调整）
        bg_b64 = res_json["captcha"]["backgroundImage"]
        if "," in bg_b64:
            bg_b64 = bg_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(bg_b64)

        with open(IMG_PATH, "wb") as f:
            f.write(img_bytes)
        print("✅ 验证码图片下载完成")
        return True
    except Exception as e:
        print(f"❌ 验证码下载失败：{e}")
        return False


# ================= 2. 标注字符框 =================
def label_boxes():
    """弹出窗口手动标注字符位置，保存到 boxes.txt"""
    if not os.path.exists(IMG_PATH):
        print("❌ 标注失败：图片不存在，请先下载验证码")
        return False

    WIN_NAME = "字符框标注 | z撤销 q保存退出"
    img = cv2.imread(IMG_PATH)
    origin_img = img.copy()
    canvas = img.copy()
    boxes = []
    drawing = False
    ix, iy = -1, -1

    def mouse_callback(event, x, y, flags, param):
        nonlocal ix, iy, drawing, canvas
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                temp = canvas.copy()
                cv2.rectangle(temp, (ix, iy), (x, y), (0, 255, 0), 2)
                cv2.imshow(WIN_NAME, temp)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            x1, y1 = min(ix, x), min(iy, y)
            w, h = abs(x - ix), abs(y - iy)
            boxes.append([x1, y1, w, h])
            print(f"新增框：[{x1}, {y1}, {w}, {h}]")
            _redraw()

    def _redraw():
        nonlocal canvas
        canvas = origin_img.copy()
        for b in boxes:
            bx, by, bw, bh = b
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cv2.imshow(WIN_NAME, canvas)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN_NAME, mouse_callback)
    cv2.imshow(WIN_NAME, canvas)

    print("\n==== 标注说明 ====")
    print("鼠标左键拖动绘制字符框")
    print("按 z 撤销上一个框")
    print("按 q 保存并退出标注")

    while True:
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('z'):
            if boxes:
                removed = boxes.pop()
                print(f"撤销框：{removed}")
                _redraw()
            else:
                print("没有可撤销的框")
    cv2.destroyAllWindows()

    if not boxes:
        print("❌ 未标注任何框")
        return False

    with open(BOXES_FILE, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(f"{b[0]},{b[1]},{b[2]},{b[3]}\n")
    print(f"✅ 标注完成，坐标已保存到 {BOXES_FILE}")
    return True


def load_boxes():
    """读取已保存的标注框"""
    if not os.path.exists(BOXES_FILE):
        return None
    boxes = []
    with open(BOXES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            arr = list(map(int, line.split(",")))[:4]
            if len(arr) == 4:
                boxes.append(arr)
    return boxes if boxes else None


# ================= 3. 识别核心工具 =================
def to_bgr3(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def auto_ellipse(h, w, config):
    if not config["USE_ELLIPSE"]:
        return False
    ratio = max(h, w) / max(1, min(h, w))
    return ratio < 1.9


def region_mask(h, w, config):
    enable = auto_ellipse(h, w, config)
    if not enable:
        return np.ones((h, w), np.uint8) * 255
    m = np.zeros((h, w), np.uint8)
    shrink = config["ELLIPSE_SHRINK"]
    cv2.ellipse(m, (w // 2, h // 2),
                (max(1, int(w / 2 * shrink)), max(1, int(h / 2 * shrink))),
                0, 0, 360, 255, -1)
    return m


def estimate_bg(patch, region, config):
    h, w = patch.shape[:2]
    if region is not None and config["USE_ELLIPSE"]:
        ring = patch[region == 0]
        if len(ring) >= 32:
            return np.median(ring, axis=0)
    m = max(2, int(min(h, w) * config["BG_MARGIN"]))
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


def fg_mask(patch, bg, region, config):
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
    min_fg, max_fg = config["MIN_FG"], config["MAX_FG"]
    if not (min_fg <= ratio <= max_fg):
        mask = (d > max(12.0, float(thr) * 0.6)).astype(np.uint8) * 255
        if region is not None:
            mask[region == 0] = 0
    return mask, d


def sanity_check(mask, config):
    ratio = float((mask > 0).mean())
    min_fg, max_fg = config["MIN_FG"], config["MAX_FG"]
    if not (min_fg < ratio < max_fg):
        return False, ratio, 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return False, ratio, 0.0
    biggest = float(stats[1:, cv2.CC_STAT_AREA].max()) / mask.size
    return biggest > 0.01, ratio, biggest


def main_color(patch, mask, d, config):
    fg = mask > 0
    if int(fg.sum()) < 8:
        return None
    keep_top = config["CORE_KEEP"]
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


def loose_hsv_mask(patch):
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 30, 30], np.uint8)
    upper = np.array([180, 255, 255], np.uint8)
    return cv2.inRange(hsv, lower, upper)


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


def ocr_img(mask, config):
    if config["OCR_ON_MASK"]:
        m = (255 - mask) if config["OCR_INVERT"] else mask
        return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return None


def ocr_confidence(mask, config):
    if not HAS_DDDDOCR:
        return 0.0
    img = ocr_img(mask, config)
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


def detect_boxes(img, config):
    if not HAS_DDDDOCR or not config["USE_DET_CROP"]:
        return []
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return []
    try:
        poses = get_det().detection(buf.tobytes())
    except Exception:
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
    best, best_area = None, -1
    for (dx, dy, dw, dh) in det_boxes:
        mx, my = dx + dw / 2, dy + dh / 2
        if x - pad <= mx <= x + w + pad and y - pad <= my <= y + h + pad:
            area = dw * dh
            if area > best_area:
                best, best_area = (dx, dy, dw, dh), area
    return best


def ocr_one(patch, mask, angle, fill_bgr, config):
    p, m = rotate_pair(patch, mask, angle, fill_bgr)
    p, m = tight_crop(p, m)
    if m.size == 0 or min(m.shape) < 4:
        return {"angle": angle, "text": None, "conf": 0.0}
    conf = ocr_confidence(m, config)
    txt = None
    if HAS_DDDDOCR:
        img = ocr_img(m, config)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            txt = get_ocr().classification(buf.tobytes())
    return {"angle": angle, "text": txt, "conf": conf}


def batch_rotate_recognize(patch, mask, fill_bgr, config):
    res_list = []
    for a in config["ANGLE_CANDIDATES"]:
        res_list.append(ocr_one(patch, mask, a, fill_bgr, config))
    res_list.sort(key=lambda x: x["conf"], reverse=True)
    return res_list


def process_single_char(patch, out_dir, idx, det_boxes, box, config):
    patch = to_bgr3(patch)
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        return []

    region = region_mask(h, w, config)
    bg = estimate_bg(patch, region, config)
    mask, d = fg_mask(patch, bg, region, config)
    ok, ratio, _ = sanity_check(mask, config)
    main = main_color(patch, mask, d, config) if ok else None

    if not ok:
        if bg_is_vivid(bg):
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            _, m2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if (m2 > 0).mean() > 0.5:
                m2 = 255 - m2
            if region is not None:
                m2[region == 0] = 0
            ok2, _, _ = sanity_check(m2, config)
            if ok2:
                mask, ok = m2, True
                main = main_color(patch, mask, None, config)

        if not ok:
            mask = loose_hsv_mask(patch)
            if region is not None:
                mask[region == 0] = 0
            ok, _, _ = sanity_check(mask, config)
            main = main_color(patch, mask, None, config) if ok else None

    # 形态学去噪
    kernel = adaptive_kernel(h)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # det 紧裁剪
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
    fill = tuple(int(v) for v in bg) if config["FILL_WITH_BG"] else (0, 0, 0)
    rec_list = batch_rotate_recognize(patch, mask, fill, config)

    # 保存调试图
    if config["SAVE_DEBUG"]:
        os.makedirs(out_dir, exist_ok=True)
        best = rec_list[0]
        p_best, m_best = rotate_pair(patch, mask, best["angle"], fill)
        p_best, m_best = tight_crop(p_best, m_best)
        cv2.imwrite(f"{out_dir}/{idx:02d}_best_mask.png", m_best)
        cv2.imwrite(f"{out_dir}/{idx:02d}_ocr_input.png", ocr_img(m_best, config))

    # 只返回非空文字候选
    return [item["text"] for item in rec_list if item["text"] is not None]


# ================= 4. 单套识别入口 =================
def run_recognition(config):
    """按指定配置跑完整套识别，返回 6 个字符的候选列表"""
    if not HAS_DDDDOCR:
        print("❌ 未安装 ddddocr，无法识别")
        return []

    img = cv2.imread(IMG_PATH)
    if img is None:
        print("❌ 识别失败：图片不存在")
        return []

    boxes = load_boxes()
    if not boxes:
        print("❌ 识别失败：未找到标注框")
        return []

    out_dir = config["OUT_DIR"]
    if config["SAVE_DEBUG"]:
        os.makedirs(out_dir, exist_ok=True)

    det_boxes = detect_boxes(img, config)
    print(f"🔍 ddddocr 检测到 {len(det_boxes)} 个文字框")

    all_texts = []
    for idx, (x, y, w, h) in enumerate(boxes):
        patch = img[y:y + h, x:x + w]
        texts = process_single_char(patch, out_dir, idx, det_boxes, (x, y, w, h), config)
        all_texts.append(texts)
        print(f"  第{idx}位候选：{texts}")
    return all_texts


# ================= 主入口 =================
if __name__ == "__main__":
    print("====== 验证码识别主程序 ======")

    # 1. 下载图片
    if not os.path.exists(IMG_PATH):
        print("\n[1/5] 下载验证码图片...")
        if not download_captcha():
            exit(1)
    else:
        print("\n[1/5] 检测到本地 captcha.png，跳过下载")
        print("       重新下载请删除 captcha.png")

    # 2. 标注框
    if not os.path.exists(BOXES_FILE):
        print("\n[2/5] 未找到 boxes.txt，启动标注工具...")
        if not label_boxes():
            exit(1)
    else:
        print(f"\n[2/5] 检测到 {BOXES_FILE}，直接使用标注坐标")
        print("       重新标注请删除 boxes.txt")

    # 3. 两套参数识别
    print("\n[3/5] 运行第一套参数（first）...")
    first_res = run_recognition(FIRST_CONFIG)

    print("\n[4/5] 运行第二套参数（second）...")
    second_res = run_recognition(SECOND_CONFIG)

    # 4. 合并结果（去重，first优先）
    print("\n[5/5] 合并两套识别结果...")
    merged = []
    char_count = len(first_res)
    for i in range(char_count):
        seen = set()
        combined = []
        for t in first_res[i]:
            if t not in seen:
                seen.add(t)
                combined.append(t)
        for t in second_res[i]:
            if t not in seen:
                seen.add(t)
                combined.append(t)
        merged.append(combined)

    print("\n====== 最终合并结果 ======")
    print(f"共 {char_count} 个字符位置，每个位置约 {len(merged[0]) if merged else 0} 个候选")
    for i, cand in enumerate(merged):
        print(f"  第{i}位：{cand}")
