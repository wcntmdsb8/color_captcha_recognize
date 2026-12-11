# color_captcha_recognize

面向「点击图中指定文字」型彩色字符验证码（`WORD_IMAGE_CLICK`）的识别与轨迹模拟工具包。

项目针对的验证码特征：**近黑底色 + 灰色/彩色汉字 + 高饱和青蓝干扰曲线与小圆圈**，需要按提示依次点击 4 个指定字符。整条链路分两部分：

- `color_captcha_recognize/`：验证码取图、字符定位、**按颜色分离 + 多角度旋转**的单字识别流水线；
- `move_path/`：点击轨迹（`trackList`）的可视化、生成与时间序列统计。

---

## 1. 原理概览

ddddocr 直接识别这类彩色小字效果很差，本项目不走「整图端到端识别」，而是走**颜色分离 + 结构化预处理**路线：

```
下载验证码 ──┬─ backgroundImage（300x180 底图，含 4 个待点字符）
             └─ templateImage（提示字，"要点哪几个字"）
        │
        ├─ 人工/半自动 框出 4 个字符位置（boxes.txt）
        │
        └─ 对每个字符块逐一套组合：
              4 种取色算法 × 4 档容差 × 5 个旋转角度
                    │
                    ├─ LAB 距离软阈值抠图 → 强制归一为「白底黑字」
                    ├─ 小角度旋转扩画幅（补偿框选偏差）
                    └─ ddddocr 单字分类
                          │
                          ├─ 命中剩余目标字符池 → 立即停止该字后续组合
                          └─ 4 个目标全部命中 → 整轮提前结束
```

核心思路是：干扰线颜色饱和度高、背景近黑、字是灰/彩色但饱和度低，**用 HSV 饱和度把干扰线剥掉、用 LAB 距离把目标字抠出来**，再转成 ddddocr 友好的白底黑字单字图，最后用少量旋转角度兜底框选误差。

---

## 2. 目录结构

```
color_captcha_recognize/
├── color_captcha_recognize/        # 识别流水线
│   ├── main.py                     # 主入口：批量组合测试 + 命中即停
│   ├── config.py                   # 全局配置、ddddocr 单例、目标字符池
│   ├── captcha_download.py         # 拉取验证码并 base64 落盘
│   ├── labeling.py                 # 交互式鼠标框选字符（boxes.txt 读写）
│   ├── color_extract.py            # 四种取色算法
│   ├── mask_gen.py                 # LAB 软阈值抠图 + 极性归一
│   ├── rotate.py                   # 扩画幅旋转
│   ├── debug_vis.py                # 调试图落盘、多角度拼接对比
│   ├── io_utils.py                 # 中文路径安全的 imread / imwrite
│   └── recognize_template.py       # 独立解析 template.png → 目标字符池
├── move_path/                      # 轨迹相关
│   ├── config.py                   # 轨迹模块集中配置
│   ├── json_to_path.py             # trackList 可视化（双坐标系叠加）
│   ├── path_to_json_gen.py         # 由 4 个点击坐标正向生成 trackList
│   ├── path_to_json_tem.py         # 复用真人模板 t 序列，只重写坐标
│   ├── ts.py                       # 统计相邻事件 t 间隔
│   └── https_json.json             # 真人轨迹模板
├── test_pictures/                  # 测试用验证码与模板图
├── boxes.txt                       # 字符框坐标
└── README.md
```

---

## 3. 环境与依赖

- Python 3.9+
- OpenCV、NumPy、Requests、ddddocr、Matplotlib

```bash
pip install opencv-python numpy requests matplotlib ddddocr
```

> ddddocr 首次导入会加载内置模型，冷启动约 1~3 秒；本项目在 `config.py` 中做成**全局单例**，避免每个字符块重复加载。

---

## 4. 快速开始

### 4.1 识别验证码

```bash
python color_captcha_recognize/main.py
```

首次运行流程：

1. 若 `config.EVERY_RUN_DOWNLOAD = True`，每次运行都会重新下载验证码底图与模板图；否则复用本地 `captcha.png`，不存在才下载。
2. 模板图会被自动解析成目标字符池 `config.TARGET_CHARS`（无需手填）。
3. 若 `boxes.txt` 不存在，会弹出窗口让你**鼠标拖框**标注 4 个字符位置：左键拖动画框、`z` 撤销、`q` 保存退出。
4. 按「取色 × 容差 × 角度」组合逐个识别，结果与命中图落到 `debug_masks/`。

### 4.2 只解析模板图

```bash
python -c "from color_captcha_recognize.recognize_template import export_target_chars; print(export_target_chars('template.png'))"
```

输出即这张图要求点击的字符列表，可直接写入 `config.TARGET_CHARS`。

### 4.3 轨迹相关

```bash
python -m move_path.json_to_path        # 读 https_json.json，画轨迹对比图
python -m move_path.path_to_json_tem    # 用真人模板的 t 序列重新生成轨迹
python -m move_path.path_to_json_gen    # 纯参数化生成（事件数由 INTERVAL 决定）
python -m move_path.ts                  # 打印相邻 t 间隔统计
```

---

## 5. 关键配置（`color_captcha_recognize/config.py`）

| 配置项 | 说明 |
|---|---|
| `CAPTCHA_URL` | 验证码接口地址 |
| `IMG_PATH` / `TAR_PATH` | 底图 / 模板图落盘路径 |
| `BOXES_FILE` | 字符框坐标文件（`x,y,w,h` 每行一个） |
| `EVERY_RUN_DOWNLOAD` | True 每次重新下载；False 复用本地图（调试用） |
| `TOLERANCE_LIST` | 容差测试范围，默认 `[10, 20, 30, 40]` |
| `ANGLE_LIST` | 旋转角度（逆时针为正），默认 `[0, 15, 30, 45, 60]` |
| `TARGET_CHARS` | 目标字符池，由模板图自动填充 |
| `EARLY_STOP` | 命中即停开关，需 `TARGET_CHARS` 非空且 ddddocr 可用 |
| `SAVE_PATCH` / `SAVE_ALL_MASKS` / `SAVE_MONTAGE` / `SAVE_HITS` | 各类调试图落盘开关 |
| `DEBUG_PRINT` | 每次识别结果是否打印 |

---

## 6. 模块职责明细

### 6.1 识别流水线

| 文件 | 职责 |
|---|---|
| `captcha_download.py` | 请求接口、按 `,` 切掉 base64 前缀、解码写入底图与模板图，并顺带解析目标字符池 |
| `labeling.py` | OpenCV 窗口鼠标拖框标注，坐标存 `boxes.txt`；`load_boxes()` 读回 |
| `color_extract.py` | 四种取色：**Center** 中心 20% 区域中位数 / **Edge** Canny 边缘像素中位数 / **KMeans** LAB 空间里离背景簇最远的簇 / **HSV** 饱和度前 5% 像素中位数 |
| `mask_gen.py` | 计算与目标色的 LAB 欧氏距离做**软阈值**（`tolerance` 处 255，超过 30 衰减到 0），开闭运算后按「白像素占比」强制归一为白底黑字 |
| `rotate.py` | 旋转时扩画幅（`borderValue` 补齐），避免旋转后字符被裁掉；5 个角度各出一版供 OCR 试 |
| `debug_vis.py` | `clean_debug_dir` 清旧图；`build_montage` 把同一组合 5 个角度横向拼成对比图 |
| `main.py` | 主流程：取图 → 框选 → 组合遍历 → 早停判断 → 统计输出 |
| `recognize_template.py` | 独立脚本：HSV 剥离高饱和干扰 → Otsu 取字 → 闭运算补笔画 → 去小块噪点 → 白底黑字放大 → ddddocr |

> `mask_gen.py` 的关键设计：四种取色算法返回的颜色**语义不统一**（Center/Edge 偏字色，KMeans/HSV 可能返回背景色），所以掩码最后不依赖传入色的极性，直接用前景占比判断是否反色，保证永远是白底黑字。

### 6.2 轨迹模块

`trackList` 使用**双坐标系**：

| 事件类型 | 坐标系 | 说明 |
|---|---|---|
| `click` | 图片内部坐标 | 原点 = 验证码图片左上角，范围 `(0,0)~(300,180)` |
| `move` | 屏幕/视口坐标 | 原点 = 视口左上角，即 `clientX / clientY` |

两者换算关系：

```text
screen_x = click_x + IMAGE_OFFSET_x
screen_y = click_y + IMAGE_OFFSET_y
```

`IMAGE_OFFSET` 就是验证码图片左上角在视口里的位置（`getBoundingClientRect().left/top`），随页面滚动、窗口尺寸、iframe 变化，**不能跨会话硬编码**。

| 文件 | 说明 |
|---|---|
| `json_to_path.py` | 读 `https_json.json`，把 move 画成折线、click 换算到视口坐标后画星标，输出 `track_plot.png` |
| `path_to_json_gen.py` | 参数化生成：二次贝塞尔 + `sin^0.65` 速度剖面（起步/收尾慢、中段快）+ 平滑噪声抖动，事件数由 `INTERVAL` 与时长决定 |
| `path_to_json_tem.py` | **推荐方案**：完全复用真人模板的 `t` 序列与事件条数，只重写坐标，因此事件数、采样节奏与真人一致，不会出现「只生成 80 条、真人 180 条」的破绽 |
| `ts.py` | 按 `t` 排序后逐对求差，输出事件数、间隔最小/最大/平均值 |

模板复用脚本会校验「模板 click 个数 == 传入点击坐标个数」，不一致直接抛异常，避免悄悄生成错位轨迹。

---

## 7. 常见问题

**1）`UserWarning: Glyph xxxxx missing from font(s) DejaVu Sans`**

Matplotlib 默认字体没有中文字形，坐标轴/标题里的中文会变方框。在脚本绘图前加：

```python
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']      # Windows
# plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']   # Linux
plt.rcParams['axes.unicode_minus'] = False
```

**2）读图报 `NoneType` / 中文路径打不开**

OpenCV 的 `imread` 不支持中文路径，统一用 `io_utils.cv_imread / cv_imwrite`（`np.fromfile` + `cv2.imdecode`）。

**3）`import captcha_download` 就自动下载了一次**

`captcha_download.py` 文件末尾有一行无条件执行的 `download_captcha()`，导包即触发下载，且会覆盖 `config.TARGET_CHARS`。调试时应注释掉这一行，只保留 `__main__` 内的调用。

**4）轨迹点错位、click 红点跑到轨迹外面**

说明 `IMAGE_OFFSET` 不对。用 `el.getBoundingClientRect()` 实测验证码图片左上角的 `left/top` 填进去；`move_path/config.py` 里当前用「最后两个事件差值」反推偏移，只是该份模板数据下的取巧写法。

**5）生成轨迹事件数太少**

用 `path_to_json_tem.py`，不要用 `path_to_json_gen.py`。前者继承真人模板的条数与节奏，后者按 `INTERVAL` 重算，很容易比真人短一半。

**6）每次下载新图后 boxes.txt 失效**

`boxes.txt` 只对应某一版底图，换了图必须重新标注。这是当前流程的主要人工瓶颈。

---

## 8. 已知限制与改进方向

- **框选仍需人工**：可从「模板字轮廓 + 底图前景连通域」做半自动候选框，再人工微调；
- **组合搜索成本高**：4 色 × 4 容差 × 5 角度 = 80 次 OCR/字，早停能省一部分，可按命中率动态裁剪容差与角度集合；
- **坐标系依赖实测量**：`IMAGE_OFFSET` 需在浏览器侧实时采集（`getBoundingClientRect`），硬编码必然失效；
- **模板复用的前提**：模板轨迹的 click 数量与目标一致，否则需重建模板。

---

## 9. 免责声明

本项目仅用于**图像处理与 OCR 算法研究**（颜色分离、软阈值抠图、小角度旋转补偿、时序轨迹可视化）。请勿用于绕过他人系统的访问控制；在真实站点上使用前，请确认已获得站点所有者授权，并遵守相关法律法规与平台服务条款。

> （注：部分内容由豆包 AI 生成）