# ===========================json_to_path.py===========================
import json
DATA = json.loads(open(r'gen_from_template_output.json', encoding='utf-8').read())  # 方式A：读取 JSON 文件
# 方式B：直接粘贴 trackList 列表，例如 DATA = [{"x":129,"y":47,"type":"click","t":0}, ...]
OUT = r"track_plot.png"  # 输出图像路径

# ========================= path_to_json_template.py =========================
CLICKS_IMAGE_COORD = [(129, 47), (51, 47), (202, 49), (50, 125)]  # <- 图片坐标系，换成你的坐标
INTERVAL = 7        # 目标采样间隔 ms  path_to_json_gen.py
TEMPLATE_PATH = "https_json.json"   # 模板文件
OUTPUT_PATH = "gen_from_template_output.json"
JSDX = "11111111111"  # 手机号

# ========================== 共同(both) =========================
BG_W, BG_H = DATA['gendata']['bgImageWidth'], DATA['gendata']['bgImageHeight']  # 背景图尺寸
IMAGE_OFFSET = (DATA['gendata']['trackList'][-2]['x']-DATA['gendata']['trackList'][-1]['x'], DATA['gendata']['trackList'][-2]['y']-DATA['gendata']['trackList'][-1]['y'])  # 图片左上角在屏幕上的位置 (left, top)，与生成脚本保持一致

DEBUG = True  # 是否打印调试信息
