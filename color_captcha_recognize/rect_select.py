import cv2
import numpy as np

WIN_NAME = "draw box | z撤销 q退出"
img_path = "captcha.png"
save_file = "boxes.txt"

img = cv2.imread(img_path)
if img is None:
    print("图片读取失败！")
    exit()

origin_img = img.copy()
canvas = img.copy()
boxes = []
drawing = False
ix, iy = -1, -1

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, canvas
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
        w = abs(x - ix)
        h = abs(y - iy)
        boxes.append([x1, y1, w, h])
        print(f"新增框：[{x1}, {y1}, {w}, {h}]")
        redraw()

def redraw():
    global canvas
    canvas = origin_img.copy()
    for b in boxes:
        bx, by, bw, bh = b
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
    cv2.imshow(WIN_NAME, canvas)

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(WIN_NAME, mouse_callback)
cv2.imshow(WIN_NAME, canvas)

print("==== 标注说明 ====")
print("鼠标拖动画框，z 撤销，q 退出并保存坐标")
while True:
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break
    elif k == ord('z'):
        if boxes:
            removed = boxes.pop()
            print(f"撤销：{removed}")
            redraw()
        else:
            print("无可撤销")

cv2.destroyAllWindows()

# 保存到文本
with open(save_file, "w", encoding="utf-8") as f:
    for b in boxes:
        f.write(f"{b[0]},{b[1]},{b[2]},{b[3]}\n")
print(f"\n框坐标已保存到 {save_file}")
