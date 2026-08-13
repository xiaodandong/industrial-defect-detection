# 方法记录：ONNX 与 TensorRT 部署优化

## 1. 原理

推理加速技术栈：
```
PyTorch (FP32) → ONNX → TensorRT / 量化 (FP16/INT8)
```

| 阶段 | 作用 |
|------|------|
| ONNX | 框架无关的标准化部署格式，跨平台 |
| TensorRT | NVIDIA 专属推理优化器，层融合 + 最优 kernel |
| FP16/INT8 | 半精度/整数量化，省显存带宽 |

## 2. 本项目实现

### ONNX 导出与对比（`src/11_export_onnx.py`）
- 用 ultralytics 导出 best.pt → best.onnx
- onnxruntime 加载，与 PyTorch 对比速度 + 验证结果一致性
- 补充 FP16 ONNX（`src/12_tensorrt.py` 回退路径）

### TensorRT（`src/12_tensorrt.py`）
- `export(format="engine", half=True)` 导出 FP16 引擎

## 3. 实测结果（RTX 3050，YOLOv8s，640×640）

| 推理方式 | 延迟 | FPS | 模型大小 |
|---------|------|-----|---------|
| PyTorch FP32 | 16.0 ms | 62 | 22.5 MB |
| ONNX FP32 (GPU) | 17.7 ms | 57 | 44.8 MB |
| ONNX FP16 | 16.5 ms | 61 | **21.4 MB** |
| TensorRT FP16 | Windows 无法安装 | - | - |

### 结果一致性验证
- PyTorch vs ONNX：检测数量完全一致（6 vs 6），框差异 **0.000px** ?

## 4. 遇到的问题与解决

| 问题 | 解决 |
|------|------|
| onnxruntime-gpu 1.28 需要 CUDA 13 DLL | 降级到 1.20.2 匹配 CUDA 12 |
| CUDA DLL 不在 PATH | 脚本里把 torch/lib 加入 PATH |
| TensorRT 无 Windows pip 包 | Linux 上 `pip install tensorrt` 或 NVIDIA 官网下载 |

## 5. 关键结论（核心认知）

> **为什么单图没加速（0.85x~0.97x）？**
> ```
> 小模型 + 单张图:
>   预处理/后处理(CPU) > 数据拷贝(PCIe) > GPU计算(很少)
>   → 加速 GPU 计算（FP16/TensorRT）收益被 IO 瓶颈稀释
> ```
>
> **TensorRT/FP16 的真正价值场景**：
> - 大批量推理（batch 32+）
> - 视频流/连续帧、多路工业相机并发
> - 大模型（计算占比高）
> - 边缘低延迟设备
>
> 小模型单张检测，PyTorch 62 FPS 已够用，不必盲目上 TensorRT。
> 详细笔记见 `docs/03-部署优化笔记.md`。

## 6. 复现命令
```powershell
# ONNX 导出 + 对比
python src\11_export_onnx.py
# TensorRT / FP16 对比
python src\12_tensorrt.py
```
