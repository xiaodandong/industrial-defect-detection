# 方法记录：YOLOv8 目标检测

## 1. 原理

- **单阶段目标检测**：一次前向直接输出"框 + 类别 + 置信度"
- 工业缺陷检测的**绝对主力**（实时、易部署）
- YOLOv8s：small 版本，约 11.1M 参数，640×640 输入
- 输出：每个缺陷框的 `(x1,y1,x2,y2) + 类别 + 置信度`

## 2. 本项目实现

### 数据转换（`src/datasets/deeppcb2yolo.py`）
- DeepPCB 标注 `x1 y1 x2 y2 type` → YOLO 格式 `class cx cy w h`（归一化）
- 6 类：open, short, mousebite, spur, copper, pinhole（type 1-6 → 0-5）
- 输出：1000 训练 / 500 验证 + `deeppcb.yaml`

### 训练（`src/05_yolo_train.py`）
- 模型：`yolov8s.pt`（COCO 预训练）
- 参数：imgsz 640, batch 16, epochs 50, Adam

### 推理（`src/09_inference.py`）
- 加载 best.pt，对测试图检测，画框 + 类别 + 置信度

## 3. 实测结果

```
50 epochs（约 40 分钟）
mAP50      : 0.9718（97.2%）
mAP50-95   : 0.6980
精确率     : 0.956
召回率     : 0.943
推理速度   : 5.5ms/张（≈180 FPS，训练时）/ 15ms（PyTorch 推理）
```

### 各类别
| 缺陷 | mAP50 | |
|------|-------|---|
| mousebite 缺口 | 0.989 | ? |
| pinhole 针孔 | 0.986 | ? |
| copper 露铜 | 0.983 | ? |
| spur 毛刺 | 0.978 | ? |
| open 断路 | 0.974 | ? |
| short 短路 | 0.921 | ? 最难 |

### 推理验证
- 4 个测试样本，检测数量与真实标注**完全一致**（6/6, 7/7, 6/6, 4/4）
- 置信度普遍 0.75~0.93

## 4. 遇到的问题与解决

| 问题 | 解决 |
|------|------|
| yolov8s.pt 从 GitHub 下载卡住 | gh-proxy.com 镜像 + curl 断点续传 |
| 绘图字体下载慢 | 一次性小文件，等待即可 |

## 5. 关键结论

> **对比传统方法**：同一数据集，OpenCV 差分法误报 24-28 框/图，
> YOLO 达到 **97% mAP + 检测数量与标注完全一致**。
> 这就是工业界用深度学习做检测的根本原因。

## 6. 复现命令
```powershell
# 1. 转数据
python src\datasets\deeppcb2yolo.py
# 2. 训练
python src\05_yolo_train.py
# 3. 推理
python src\09_inference.py
```
