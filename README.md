# 工业缺陷检测学习项目

> 学习和测试各种工业缺陷检测方法（目标检测 / 分割 / 异常检测 / 传统CV / 视觉大模型）

## 环境信息

| 项目 | 配置 |
|------|------|
| 系统 | Windows |
| CPU | Intel Core i5-13450HX（10核16线程） |
| 内存 | 16GB |
| GPU | NVIDIA GeForce RTX 3050 **6GB** Laptop GPU |
| 驱动 | 581.95（支持 CUDA 13.0） |
| Python | 3.12（虚拟环境 `.venv`） |
| PyTorch | 2.6.0 + cu124（CUDA 12.4） |

## 目录结构

```
industrial-defect-detection/
├── .venv/          # Python 虚拟环境（勿提交）
├── datasets/       # 数据集（DeepPCB 原始 + YOLO + Mask 格式）
├── src/            # 学习代码（12+ 个可复现脚本）
├── docs/           # 学习文档 + 部署过程记录 + 各方法记录
├── runs/           # 训练输出、模型权重、可视化结果
├── wheels/         # 离线 wheel（PyTorch CUDA 版）
├── logs/           # 安装/运行日志
├── requirements.txt
└── README.md
```

## 项目文档索引

### 学习文档
| 文档 | 内容 |
|------|------|
| `docs/00-学习路线.md` | 四阶段完整学习路线图 |
| `docs/01-深度学习基础.md` | 深度学习理论 + 代码示例 |
| `docs/02-工业检测案例集.md` | 6 大工业场景（PCB/钢材/电池/纺织等） |
| `docs/03-部署优化笔记.md` | 部署加速实测记录 |
| `docs/04-完整部署过程记录.md` | 全过程 + 完整踩坑清单 |

### 各方法独立记录
| 方法 | 文件 | 实测成果 |
|------|------|---------|
| CNN / 迁移学习 | `docs/methods/01-*.md` | MNIST 98.6% · 微调 95% |
| YOLO 检测 | `docs/methods/02-*.md` | **mAP50 97.2%** |
| U-Net 分割 | `docs/methods/03-*.md` | **Dice 0.845** |
| 自编码器异常检测 | `docs/methods/04-*.md` | AUC 0.598（原理学习） |
| PatchCore 异常检测 | `docs/methods/05-*.md` | AUC 0.603（选型认知） |
| ONNX / TensorRT | `docs/methods/06-*.md` | FP16 模型减半 |

## 快速开始

### 1. 激活虚拟环境（PowerShell）

```powershell
# 注意：直接敲 python 会被 Inkscape 自带 Python 劫持，务必激活本环境的 venv
F:\industrial-defect-detection\.venv\Scripts\Activate.ps1
```

> 如果报"禁止运行脚本"，先执行一次：
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 2. 验证 GPU 可用

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

应输出：`True NVIDIA GeForce RTX 3050 Laptop GPU`

## 学习路线

| 阶段 | 内容 | 数据集 |
|------|------|--------|
| 1 | OpenCV 传统方法（差分/阈值） | DeepPCB |
| 2 | YOLOv8 目标检测 | DeepPCB / NEU-DET |
| 3 | U-Net 语义分割 | DeepPCB mask |
| 4 | 异常检测（PatchCore / PaDiM） | MVTec AD |
| 5 | 生成式（VAE / AnoGAN） | MVTec AD |
| 6 | 视觉大模型推理 | MVTec AD |

## 常见问题

- **显存不足（OOM）**：batch size 降到 8 或 4，或输入尺寸降到 512
- **磁盘空间**：数据放本目录（F盘 NVMe SSD），避免占用 C 盘
