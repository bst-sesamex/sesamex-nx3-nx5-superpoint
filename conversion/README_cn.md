[English](./README.md) | 简体中文

# SuperPoint 模型转换说明

本文档介绍 SuperPoint 在 SesameX NX-5000-D016-M 与 NX-3000-D008-M 平台上的模型转换流程，包含三个步骤：导出 ONNX → 准备校准数据 → 使用 `bstnnx_run` 量化编译。

## 已发布模型
| 模型 | 输入 | 输出 | 运行时格式 |
| :--- | :--- | :--- | :--- |
| superpoint | `image` `[1, 3, 480, 640]`（板端输入 UINT8 BGR 平面 WHD，硬件 Prep 完成 BGR→RGB 与 `/256`） | `semi` `[1, 65, 60, 80]`（INT8 DWH），`desc` `[1, 256, 60, 80]`（INT8 DWH） | `.bin` 模型包 |

## 三步转换流程
### 第 1 步：导出 ONNX
上游官方实现：`rpautrat/SuperPoint`（`superpoint_v6_from_tf.pth`，MIT 协议）— https://github.com/rpautrat/SuperPoint。
归档的静态 ONNX 模型（`assets/superpoint/superpoint.onnx`，opset 17，`1x3x480x640`）应用了两项数学完全等价的 NPU 友好改写：
1. **RGB→Gray 权重折叠**：将 `gray = 0.299 R + 0.587 G + 0.114 B` 折叠进第一层 `Conv2d`，使模型直接接收 RGB 输入并利用 NX-5000-D016-M 硬件 Prep 引擎完成色彩转换与归一化。
2. **CPU 侧 L2 归一化与关键点解码**：NPU 输出原始检测分支 logits `semi`（`[1, 65, 60, 80]`）与原始稠密描述子 `desc`（`[1, 256, 60, 80]`），全图仅含纯 CNN 算子（`Conv + BN + ReLU + MaxPool`，1 个 NPU task、零 DSP 算子）。在 CPU 双线性采样时先对 4 个网格角点分别做 L2 归一化再插值，与在 NPU 上对整张描述子图做 L2 归一化数学完全等价（与官方 PyTorch 误差 `max |diff| = 7.15e-7`）。

### 第 2 步：准备校准数据
在 `calibration_images/hpatches_640x480/` 下准备缩放到 `640×480`（`cv2.INTER_AREA`）的 HPatches 校准集图像（与测试场景严格隔离，24 个场景共 144 张图像）。`configs/c1200/superpoint_c1200.yaml` 中的 `image_process_config` 配置硬件 BGR→RGB 转换及 `scale: [0.00390625, 0.00390625, 0.00390625]`（$1/256$）。

### 第 3 步：使用 `bstnnx_run` 量化编译
在 BSTNNX 8.3.1 x86 Docker 容器内执行：
```shell
cd conversion
bstnnx_run --config configs/c1200/superpoint_c1200.yaml   # NX-5000-D016-M
bstnnx_run --config configs/a1000/superpoint_a1000.yaml   # NX-3000-D008-M
```

## 输出协议
参考 `runtime/python/pybsnn_demo.py` 与 `runtime/cpp/src/superpoint_post.cpp`：
- `semi`：`DWH` INT8（`size=[65, 80, 60, 1]`，`pitch=[80, 80, 60, 1]`，`scale=0.125`）→ 65 通道 Softmax → 去除 dustbin 通道 → 8×8 Depth-to-Space 恢复 `480×640` 响应图 → NMS → 去边界 → 阈值与 Top-K 筛选。
- `desc`：`DWH` INT8（`size=[256, 80, 60, 1]`，`pitch=[256, 80, 60, 1]`，`scale=0.0078125`）→ 关键点位置 4 角点 L2 归一化 + 双线性插值 → 最终 L2 归一化。

## 转换环境
`bstnnx_run` 编译工具链运行于 x86 Docker 容器中，不随本仓库分发，请通过官方渠道获取对应工具链。
