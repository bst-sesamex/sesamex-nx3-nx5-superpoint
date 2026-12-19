English | [简体中文](./README_cn.md)

# SuperPoint Model Conversion

This document describes the conversion workflow for SuperPoint on SesameX NX-5000-D016-M and NX-3000-D008-M. Model conversion consists of three steps: Export ONNX → Prepare Calibration Data → Quantized Compilation with `bstnnx_run`.

## Published Models
| Model | Input | Outputs | Runtime Format |
| :--- | :--- | :--- | :--- |
| superpoint | `image` `[1, 3, 480, 640]` (UINT8 BGR planar WHD on board; hardware Prep does BGR→RGB and `/256`) | `semi` `[1, 65, 60, 80]` (INT8 DWH), `desc` `[1, 256, 60, 80]` (INT8 DWH) | `.bin` model package |

## Three-Step Conversion Workflow
### Step 1: Export ONNX
Upstream implementation: `rpautrat/SuperPoint` (`superpoint_v6_from_tf.pth`, MIT license) — https://github.com/rpautrat/SuperPoint.
The exported static ONNX (`assets/superpoint/superpoint.onnx`, opset 17, `1x3x480x640`) applies two mathematically equivalent NPU-friendly rewrites:
1. **RGB→Gray folding**: folds `gray = 0.299 R + 0.587 G + 0.114 B` into the first `Conv2d` layer so the model consumes RGB directly and leverages the NX-5000-D016-M hardware Prep engine.
2. **CPU-side L2 normalization & decoding**: outputs raw detector logits `semi` (`[1, 65, 60, 80]`) and raw dense descriptors `desc` (`[1, 256, 60, 80]`), keeping the NPU graph 100% pure CNN (`Conv + BN + ReLU + MaxPool`, 1 single NPU task, zero DSP ops). Normalizing the 4 bilinear grid corners on CPU during descriptor sampling is mathematically identical to dense L2 normalization (`max |diff| = 7.15e-7` vs. official PyTorch).

### Step 2: Prepare Calibration Data
Prepare 640×480 stretch-resized (`cv2.INTER_AREA`) HPatches calibration images under `calibration_images/hpatches_640x480/` (disjoint from the HPatches test scenes; 24 scenes / 144 images). `image_process_config` in `configs/c1200/superpoint_c1200.yaml` configures hardware BGR→RGB conversion and `scale: [0.00390625, 0.00390625, 0.00390625]` ($1/256$).

### Step 3: Quantized Compilation with `bstnnx_run`
Run inside the BSTNNX 8.3.1 x86 Docker container:
```shell
cd conversion
bstnnx_run --config configs/c1200/superpoint_c1200.yaml   # NX-5000-D016-M
bstnnx_run --config configs/a1000/superpoint_a1000.yaml   # NX-3000-D008-M
```

## Output Protocol
Refer to the decoding implementation in `runtime/python/pybsnn_demo.py` and `runtime/cpp/src/superpoint_post.cpp`:
- `semi`: `DWH` INT8 (`size=[65, 80, 60, 1]`, `pitch=[80, 80, 60, 1]`, `scale=0.125`) → 65-channel softmax → drop dustbin channel → depth-to-space (8×8) → `480×640` score map → NMS → border removal → threshold & Top-K.
- `desc`: `DWH` INT8 (`size=[256, 80, 60, 1]`, `pitch=[256, 80, 60, 1]`, `scale=0.0078125`) → per-corner L2-normalized bilinear interpolation at keypoint locations → final L2 normalization.

## Conversion Environment
The `bstnnx_run` compilation toolchain runs inside an x86 Docker container and is not distributed with this repository. Please obtain the corresponding toolchain package through official channels.
