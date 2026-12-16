# CameraCalibration —— 单视图平面量测标定案例

> 使用 `cases/CameraCalibration/image/11111.bmp` 构建“单视图平面量测标定”。
>
> 适用场景：固定相机、固定镜头、固定工作距离，产品待测平面与标定板平面共面，仅做二维尺寸/位置测量。
>
> 不适用场景：完整相机内参/镜头畸变标定、产品有高度起伏、换镜头或变焦、任意深度三维测量。

---

## 1. 输入图片与标定板

| 项目 | 值 |
|------|----|
| 输入图片 | `cases/CameraCalibration/image/11111.bmp` |
| 图像分辨率 | `9344 × 7000` |
| 标定板类型 | OpenCV ChArUco Board |
| Pattern 模式 | `legacy_pattern = True` |
| Marker 字典 | `DICT_7X7_1000` |
| 方格数量 | `49 × 40` |
| 方格尺寸 | `7 mm` |
| 标定板尺寸 | `343 mm × 280 mm` |
| 板型号 | `GQ-FL4940-7` |
| 图像方向 | 标定板相对图像旋转约 180°（矫正后恢复正向） |

> `marker_length_mm` 配置为 `4.2`（实测约 4.1 mm）；该参数不影响 ChArUco 棋盘格角点坐标，对结果影响 < 0.1 px。

---

## 2. 目录结构

```text
cases/CameraCalibration/
├── image/
│   └── 11111.bmp                      # 相机拍摄的完整标定板图像
├── configs/
│   └── planar_metrology.json          # 标定板、预处理、单应矩阵、矫正参数
├── scripts/
│   ├── common.py                      # 路径解析与配置加载
│   ├── run_planar_calibration.py      # 检测 → 单应矩阵 → 矫正当前标定图
│   └── apply_rectification.py         # 复用标定矩阵矫正后续产品图
└── outputs/
    ├── planar_calibration.json        # 平面量测标定档案（矩阵 + 质量控制）
    ├── report.json                    # 检测/拟合/矫正/验证报告
    ├── detected_corners_preview.jpg   # 原图上检测到的 ChArUco 角点
    ├── rectified_calibration_board.jpg # 应用矩阵矫正后的标定板图（9344×7000）
    └── rectified_preview.jpg          # 矫正结果预览图
```

---

## 3. 运行流程

全部命令在项目根目录 `F:\industrial-defect-detection` 下执行，使用项目虚拟环境 Python：

```powershell
# 1) 单视图平面量测标定 + 矫正当前标定图
.\.venv\Scripts\python.exe cases\CameraCalibration\scripts\run_planar_calibration.py

# 2) 后续产品图复用该标定矩阵进行矫正
.\.venv\Scripts\python.exe cases\CameraCalibration\scripts\apply_rectification.py `
  --image cases\CameraCalibration\image\11111.bmp `
  --output cases\CameraCalibration\outputs\rectified_from_apply.jpg
```

`run_planar_calibration.py` 的处理步骤：

1. 读取配置 `configs/planar_metrology.json`；
2. 读取 `11111.bmp`，校验分辨率 `9344 × 7000`；
3. 转灰度并做 CLAHE 光照归一化（抑制竖向阴影带影响）；
4. 使用 `CharucoBoard(49×40, 7mm, legacy=True, DICT_7X7_1000)` 检测 Marker 与 ChArUco 角点；
5. 将检测角点与标定板物理坐标（mm）匹配；
6. 使用 RANSAC 拟合板面(mm) → 图像(px) 的单应矩阵，并用内点重新精拟合；
7. 保存 `planar_calibration.json` 与 `report.json`；
8. 计算矫正矩阵并矫正当前标定图，输出正射图；
9. 在矫正图上重新检测角点并与标准毫米网格比对，形成验证结果。

---

## 4. 矩阵定义与图像矫正流程

### 4.1 标定阶段：求平面到图像的单应矩阵

设标定板棋盘格角点的物理坐标为：

```text
P_mm = (X, Y, 1)
```

图像中对应角点像素坐标为：

```text
p_px = (u, v, 1)
```

由 `cv2.findHomography` 求得：

```text
p_px ~ H_board_to_image · P_mm
```

矩阵保存在 `planar_calibration.json`：

```json
{
  "board_to_image_matrix": [[...],[...],[...]],
  "image_to_board_matrix": [[...],[...],[...]]
}
```

其中 `image_to_board_matrix = inverse(board_to_image_matrix)`：

```text
P_mm ~ H_image_to_board · p_px
```

用途：

- 原图任意像素坐标 → 标定板平面真实毫米坐标；
- 仅对位于标定板平面上的点有效。

### 4.2 矫正矩阵

将板面以毫米为单位映射到输出正射图（像素）：

```text
S = [[s, 0, -x_min * s],
     [0, s, -y_min * s],
     [0, 0, 1]]
```

其中：

- `s = px_per_mm`（本案例 `21.847240`，即标定板面原始像素密度）；
- 当 `preserve_original_resolution = true` 时，输出尺寸直接取原图尺寸 `9344 × 7000`，输出范围以标定板中心为中心、按 `width / s` 和 `height / s` 计算；
- `x_min, y_min` 为输出范围起点。

最终矫正矩阵：

```text
M = S · H_image_to_board
```

输出尺寸：

```text
width  = (x_max - x_min) * s
height = (y_max - y_min) * s
```

本案例：

```text
bounds_mm = [-42.3485, -20.2033, 385.3485, 300.2033]
output_size = 9344 × 7000 px  @ 21.847240 px/mm
```

矩阵保存于 `report.json` 的 `rectification.matrix`：

```text
[[-1.0007741571,  0.0014261220, 9451.3408],
 [ 0.0041229357, -1.0064918038, 7062.5176],
 [ 1.3901e-06,    1.6735e-07,    1.0     ]]
```

### 4.3 应用矩阵矫正图片

```python
rectified = cv2.warpPerspective(
    image,
    M,
    (output_width, output_height),
    flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(255, 255, 255),
)
```

含义：

- `warpPerspective` 输出像素 `(u', v')` 自动反查原图对应位置采样；
- 输出图为正射平面图，每像素固定对应 `1 / px_per_mm mm`；
- 输出图中的坐标即为标定板毫米坐标（带已知偏移）。

### 4.4 从矫正图读取真实尺寸

输出图像素 `(u', v')` 转标定板毫米坐标：

```text
X_mm = u' / px_per_mm + x_min
Y_mm = v' / px_per_mm + y_min
```

本案例 `x_min = -42.34852`，`y_min = -20.20330`，`px_per_mm = 21.847240`：

```text
X_mm = u' / 21.847240 - 42.34852
Y_mm = v' / 21.847240 - 20.20330
```

两点间真实距离：

```text
distance_mm = sqrt((u2' - u1')² + (v2' - v1')²) / px_per_mm
```

也可以不先生成矫正图，直接对原图像素点使用 `image_to_board_matrix`：

```python
board_mm = cv2.perspectiveTransform(pixel_points, H_image_to_board)
```

该方式适用于后续产品图与标定图使用同一相机、同一分辨率、同一固定位姿的情况。

---

## 5. 本次运行结果

来自 `outputs/report.json`：

| 指标 | 结果 |
|------|------|
| 检测 Marker 数 | `940 / 980` |
| 检测 ChArUco 角点数 | `1732 / 1872` |
| 单应矩阵内点 | `1695 / 1732`（97.9%） |
| 单应重投影 RMS | `0.9137 px ≈ 0.0418 mm` |
| 平均误差 | `0.6518 px ≈ 0.0298 mm` |
| P99 误差 | `3.45 px ≈ 0.158 mm` |
| 最大误差 | `6.30 px ≈ 0.288 mm` |
| 板面中心比例 | `21.847 px/mm`（`0.04577 mm/px`） |
| 矫正输出 | `9344 × 7000 px @ 21.847 px/mm`（与原始图像尺寸一致） |
| 矫正后角点网格验证 | `1721` 个角点，RMS `0.966 px ≈ 0.044 mm`，通过 |

说明：矫正后图像重新检测到的 1721 个角点与毫米网格的一致性 RMS 约为 `0.044 mm`，与标定阶段拟合残差同一量级，说明单应矩阵与矫正矩阵应用正确。

---

## 6. 使用限制（量测必读）

1. **仅适用于标定板所在平面**
   - 产品测量面必须与标定板平面重合；
   - 高度差 `Δh` 会产生约 `Δh / 工作距离` 的放大倍率误差；
   - 例如工作距离约 300 mm 时，1 mm 高度差约产生 0.33% 的比例误差（100 mm 尺寸约 0.33 mm 误差）。

2. **相机与采集链路必须固定**
   - 相机位置、镜头、焦距、对焦、光圈、分辨率、图像方向必须与拍摄 `11111.bmp` 时一致；
   - 更换镜头、变焦、自动对焦或裁剪缩放后，本标定矩阵失效。

3. **未标定相机内参与镜头畸变**
   - `camera_intrinsics_calibrated = false`；
   - 单张平面图无法可靠分离焦距与畸变；
   - 当前平面拟合残差约 0.9 px 说明畸变总体较小，但不建议用于 ≤0.05 mm 的高精度或画面边缘测量；
   - 高精度量测需补充 15～30 张多姿态标定板图像做完整相机标定。

4. **标定板平整度与光照**
   - 标定板约 343 mm × 280 mm，必须平整固定；
   - 图像存在竖向阴影带，脚本通过 CLAHE 预处理提升检测率；
   - 建议量测产品图时保持照明稳定。

5. **精度验证建议**
   - 在测量平面放置已知尺寸标准件（量块/标定尺/治具）；
   - 在画面中心、四角、边缘分别测量并统计误差；
   - 确认实际误差满足工艺要求后再用于生产测量。
