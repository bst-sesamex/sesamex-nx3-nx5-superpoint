[English](./README.md) | 简体中文

# SuperPoint 模型指南

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

本目录提供 SuperPoint 的完整部署说明，包含模型转换、量化模型包、Python/C++ 运行时推理及 HPatches 精度与性能评测参考。

## 概述
- 任务类型：关键点检测与局部特征描述（Keypoint Detection & Local Feature Description）
- 论文：SuperPoint: Self-Supervised Interest Point Detection and Description (CVPRW 2018)
- 官方实现：`rpautrat/SuperPoint`（`superpoint_v6_from_tf.pth`，MIT 协议）— https://github.com/rpautrat/SuperPoint

## NPU 推理基准

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superpoint` | 1 | 4.329 / 230.99 ([1](benchmarks/a1000/superpoint-a1000/performance.md)) | 3.338 / 299.60 ([1](benchmarks/c1200/superpoint-c1200/performance.md)) |

数字链接为逐包报告。详见 [测试环境和复测命令](./evaluator/README_cn.md)。

以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

## 支持模型
| 模型 | 输入尺寸 | 任务 |
| :--- | :--- | :--- |
| superpoint | 640×480（RGB888P WHD） | 关键点检测与描述子提取 |

## 目录结构
```text
.
├── conversion/                   # 模型转换配置、ONNX/权重归档与说明
├── evaluator/                    # 精度（HPatches）与性能评测说明
├── model/                        # NX-5000-D016-M 与 NX-3000-D008-M 量化模型包及文件清单
├── runtime/python/               # PyBSNN Python 推理示例（自动识别 NX-5000-D016-M / NX-3000-D008-M）
├── runtime/cpp/                  # C++ 推理源码、CMake、build.sh 与 run_demo.sh
├── runtime/prebuild/             # 预编译 AArch64 C++ 可执行文件（superpoint-c1200、superpoint-a1000）
└── test_data/                    # 测试图像与板端输出可视化结果
```

## 快速开始

将完整仓库复制到目标板并保留目录结构和执行权限。NX-3000-D008-M 使用 `a1000`，NX-5000-D016-M 使用 `c1200`。板端需安装 libbsnnrt 0.13.0。Python 示例还需要与系统镜像匹配的 PyBSNN、NumPy 和 OpenCV。以下命令在板端仓库根目录分别执行，任选所需示例。

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

使用随附的预编译程序即可跳过编译。启动脚本根据板卡选择模型。

```bash
(cd runtime/cpp && bash run_demo.sh)
```

### 可选的主机交叉编译

在目标板配套的 SDK 容器内，从仓库根目录选择对应平台的一条命令。

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

将生成的 `runtime/prebuild/` 中对应平台的程序随仓库部署到板端，保留 `model/`、`test_data/` 和运行时依赖，再执行上面的 C++ 示例。

测试输入与板端参考结果见 `test_data/`。

## 结果图像路径
- `test_data/superpoint_kpts.jpg`：板端 C++ 单图关键点检测可视化输出（检测到 `1000` 个关键点）。
- `test_data/superpoint_matches.jpg`：板端 C++ 双图关键点提取与互最近邻描述子匹配可视化输出（`530` 对匹配点）。

## 评测说明
性能与 HPatches 精度评测细节请参见 `evaluator/README_cn.md`。
