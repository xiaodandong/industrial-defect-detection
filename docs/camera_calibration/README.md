# 单目 ChArUco 相机标定

本模块实现单目相机的 ChArUco 内参、畸变系数标定、质量门禁、独立验证和去畸变。

## 目录

```text
src/camera_calibration/
├── patterns/          # 标定板适配层
├── calibration/       # 标定、质量和独立验证
├── config.py          # 配置读取
├── profile.py         # 标定档案
├── capture.py         # 相机采图
├── undistort.py       # 图像去畸变
└── cli.py             # 命令行入口
```

## 配置

复制 `configs/camera_calibration/camera01.json` 后修改相机 ID、分辨率、棋盘格尺寸和数据目录。

`pattern.squares` 表示方格数量。对 `[7, 5]` 的板，内部 ChArUco 角点数量为 `(7-1) * (5-1) = 24`。

## 常用命令

```powershell
# 生成打印板
python -m src.camera_calibration.cli generate-board --config configs/camera_calibration/camera01.json

# 实时采图，按 S 保存，按 Q退出
python -m src.camera_calibration.cli capture --config configs/camera_calibration/camera01.json

# 离线标定
python -m src.camera_calibration.cli calibrate --config configs/camera_calibration/camera01.json

# 独立验证
python -m src.camera_calibration.cli validate --profile runs/camera_calibration/camera01/active.json --input datasets/camera_calibration/camera01/validation

# 去畸变
python -m src.camera_calibration.cli undistort --input test.jpg --profile runs/camera_calibration/camera01/active.json --output rectified.jpg
```

## 采集要求

- 至少采集 15 到 30 张有效图像。
- 图像应覆盖中心、四角和边缘。
- 使用不同距离、倾斜角度和旋转方向。
- 避免模糊、过曝、遮挡和裁切。
- 焦距、对焦、镜头和分辨率在标定期间保持不变。
- 标定图像与验证图像必须分开。

## 输出

标定成功后生成：

```text
runs/camera_calibration/camera01/
├── active.json
├── v001.json
└── report.json
```

`active.json` 是当前使用的标定档案，`report.json` 包含被剔除图像和每张图像的误差。

## 扩展方式

新的标定板应实现 `PatternAdapter`，并返回统一的三维物理点和二维图像点。标定核心、质量门禁和档案格式无需改动。

## 单视图平面量测标定

对于固定工位、固定镜头、产品与标定板共面的二维尺寸测量场景，可使用单视图平面标定：

- 模块：`src/camera_calibration/planar.py`
- 案例：`cases/CameraCalibration/`（输入 `image/11111.bmp`，标定板 49×40、7 mm、`DICT_7X7_1000`、`legacy_pattern=true`）
- 产出：`planar_calibration.json`（板面 mm ↔ 图像 px 单应矩阵及逆矩阵）、`report.json`、矫正正射图
- 流程：ChArUco 角点检测 → 板面 mm 坐标匹配 → `findHomography` → `M = S · H_inv` → `warpPerspective` 矫正
- 限制：不标定相机内参与镜头畸变；相机/镜头/对焦/分辨率变动或产品高度不共面时矩阵失效

详细说明见 `cases/CameraCalibration/README.md`。
