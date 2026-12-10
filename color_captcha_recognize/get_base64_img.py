import base64
import requests
import json
from paddleocr import PaddleOCR

results = requests.get("https://uis.zafu.edu.cn/cas/interactiveCaptcha?type=WORD_IMAGE_CLICK")
res_json = json.loads(results.text)
# print(res_json)

bg_img_text = res_json.get("captcha").get("backgroundImage")  # 获取背景图片的 base64 字符串
tg_img_text = res_json.get("captcha").get("templateImage")  # 获取目标图片的 base64 字符串

bg_img_split = bg_img_text.split(",")  # 分割字符串，获取 base64 部分
tg_img_split = tg_img_text.split(",")  # 分割字符串，获取 base64 部分

bg_img = base64.b64decode(bg_img_split[1])  # 解码背景图片的 base64 字符串
tg_img = base64.b64decode(tg_img_split[1])  # 解码目标图片的 base64 字符串

# 输出保存到图片，文件名可以自己改
with open("bg_img.png", "wb") as f:
    f.write(bg_img)
with open("tg_img.png", "wb") as f:
    f.write(tg_img)
