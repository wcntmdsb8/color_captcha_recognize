# -*- coding: utf-8 -*-
"""下载验证码底图并落盘。"""
import base64
import requests
import config
from recognize_template import export_target_chars


def download_captcha():
    """拉取验证码背景图，base64 解码后写到 config.IMG_PATH。"""
    try:
        res = requests.get(config.CAPTCHA_URL, timeout=10)
        res.raise_for_status()
        res_json = res.json()
        bg_b64 = res_json["captcha"]["backgroundImage"]
        tg_b64 = res_json["captcha"]["templateImage"]
        if "," in bg_b64:
            bg_b64 = bg_b64.split(",", 1)[1]
        if "," in tg_b64:
            tg_b64 = tg_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(bg_b64)
        tg_bytes = base64.b64decode(tg_b64)
        with open(config.IMG_PATH, "wb") as f:
            f.write(img_bytes)
        with open(config.TAR_PATH, "wb") as f:
            f.write(tg_bytes)
        print("✅ 验证码图片下载完成")

        config.TARGET_CHARS = export_target_chars(config.TAR_PATH) # 解析目标字符池
        
        return True
    except Exception as e:
        print(f"❌ 验证码下载失败：{e}")
        return False



download_captcha()