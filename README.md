English | [简体中文](./README_cn.md)

# SuperPoint Model Guide

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

This directory provides deployment instructions for the SuperPoint sample, including model conversion, quantized model packages, Python/C++ runtime inference, and HPatches evaluation references.

## Overview
- Task: Keypoint Detection & Local Feature Description
- Paper: SuperPoint: Self-Supervised Interest Point Detection and Description (CVPRW 2018)
- Official Implementation: `rpautrat/SuperPoint` (`superpoint_v6_from_tf.pth`, MIT license) — https://github.com/rpautrat/SuperPoint

## NPU inference benchmark

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superpoint` | 1 | 4.329 / 230.99 ([1](benchmarks/a1000/superpoint-a1000/performance.md)) | 3.338 / 299.60 ([1](benchmarks/c1200/superpoint-c1200/performance.md)) |

Numbered links lead to individual reports. See [test conditions and reproduction commands](./evaluator/README.md).

The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

## Supported Models
| Model | Input Size | Task |
| :--- | :--- | :--- |
| superpoint | 640×480 (RGB888P WHD) | Keypoint Detection & Description |

## Directory Structure
```text
.
├── conversion/                   # Model conversion config, ONNX/checkpoint assets & instructions
├── evaluator/                    # Accuracy / performance evaluation notes (HPatches)
├── model/                        # NX-5000-D016-M & NX-3000-D008-M quantized model packages and file list
├── runtime/python/               # PyBSNN Python inference demo (auto-detects NX-5000-D016-M / NX-3000-D008-M)
├── runtime/cpp/                  # C++ inference (source + CMake + build.sh + run_demo.sh)
├── runtime/prebuild/             # Prebuilt AArch64 C++ binaries (superpoint-c1200, superpoint-a1000)
└── test_data/                    # Test images and on-device output visualizations
```

## Quick start

Copy the repository to the target board with its directory structure and executable permissions intact. Use `a1000` for NX-3000-D008-M and `c1200` for NX-5000-D016-M. The board needs libbsnnrt 0.13.0. The Python examples also require PyBSNN for the installed image, NumPy and OpenCV. Run each example separately from the repository root on the board.

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

Skip compilation when using the supplied binaries. The launcher selects the package for the detected board.

```bash
(cd runtime/cpp && bash run_demo.sh)
```

### Optional host cross-compilation

From the repository root in the SDK container supplied for the target board, choose one command for that platform.

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

Deploy the resulting binary from `runtime/prebuild/` with the repository, including `model/`, `test_data/` and runtime dependencies. Run the C++ example above on the board.

See `test_data/` for test inputs and reference outputs.

## Result Image Path
- `test_data/superpoint_kpts.jpg`: on-device C++ single-image keypoint detection output (`1000` keypoints).
- `test_data/superpoint_matches.jpg`: on-device C++ two-image keypoint detection & mutual-NN descriptor matching output (`530` mutual matches).

## Evaluation Notes
See `evaluator/README.md` for performance and HPatches accuracy protocols.
