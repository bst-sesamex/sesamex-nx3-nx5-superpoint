English | [简体中文](./README_cn.md)

# SuperPoint Model Evaluation

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superpoint` | 1 | 4.329 / 230.99 ([1](../benchmarks/a1000/superpoint-a1000/performance.md)) | 3.338 / 299.60 ([1](../benchmarks/c1200/superpoint-c1200/performance.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

This directory documents the performance and accuracy evaluation protocols and measured results for SuperPoint compiled with **BSTNNX 8.3.1** on the SesameX NX-5000-D016-M and NX-3000-D008-M platforms.

## Prerequisites
- Board: NX-5000-D016-M or NX-3000-D008-M with `libbsnnrt.so` (`v0.13.0`) and `fw master-v8.0.0`.
- Compiler: `bsnn_tools:8.3.1` (`8.3.1-de1720ad`).
- Python 3 + `pybsnn` (for the Python demo).
- OpenCV + NumPy (for HPatches keypoint/homography evaluation).

## Dataset
- Evaluation dataset: HPatches sequences (`hpatches-sequences-release`), strictly split by scene into disjoint calibration (24 scenes, 144 images) and test sets (92 scenes, 460 image pairs: 225 illumination pairs + 235 viewpoint pairs).
- All images are stretch-resized to `640×480` (`cv2.INTER_AREA`) with ground-truth homographies rescaled accordingly.
- Quick verification images: `../test_data/image0.png`, `../test_data/image1.png`.

## Performance Benchmark (Aura C1200, BSTNNX 8.3.1)
Test conditions: NX-5000-D016-M, default auto engine (`BSNN_CORE_MASK_AUTO`), `libbsnnrt.so v0.13.0`.
- C++ benchmark: 10 warmup + 100 timed runs (`superpoint-c1200 -w 10 -n 100`), monotonic clock median.
- `bsnn_sample_internal`: 100 loops.
- PyBSNN: 5 warmup + 20 timed runs median.

| Model | Input Size | C++ NPU FPS | C++ NPU Latency | C++ E2E Latency | Queue / Sync FPS | PyBSNN FPS | Total NPU Mem |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| superpoint | 640×480 | 287.56 | 3.48 ms | 22.86 ms (43.75 FPS) | 307.74 / 231.90 | 121.97 (8.20 ms) | 4.30 MB |

C++ latency breakdown (mean over 100 runs): preprocess `2.19 ms` + NPU `3.48 ms` + postprocess (softmax + NMS + 1000-kpt descriptor sampling) `17.21 ms` = E2E `22.87 ms`.

## Performance Benchmark (Kalos A1000, BSTNNX 8.3.1)
Test conditions: NX-3000-D008-M, default auto engine (`BSNN_CORE_MASK_AUTO`), `libbsnnrt.so v0.13.0`, `fw master-v8.0.0`.

| Model | Input Size | C++ NPU FPS | C++ NPU Latency | C++ E2E Latency | Queue / Sync FPS | PyBSNN FPS | Total NPU Mem |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| superpoint | 640×480 | 213.56 | 4.68 ms | 106.92 ms (9.35 FPS) | 382.65 / 222.15 | 26.23 (38.13 ms) | 4.30 MB |

## Accuracy Benchmark (HPatches 92 Test Scenes / 460 Pairs: FP32 vs. C1200 / A1000 PTQ, BSTNNX 8.3.1)
Evaluation protocol (standard SuperPoint HPatches benchmark):
- Detector Repeatability & Localization Error: `NMS=4`, `det_threshold=0.005`, `remove_borders=4`, top-300 shared keypoints, `eps=3 px`.
- Homography Estimation & Matching Score (MMA@3px): `NMS=8`, top-1000 shared keypoints, mutual nearest-neighbour matching (L2), `cv2.findHomography(..., cv2.RANSAC, 3.0)`, mean 4-corner reprojection error (`H@1/3/5 px`, `AUC@3 px`).

| Split (Pairs) | Model | Repeatability | Loc Err (px) | H@1 px | H@3 px | H@5 px | H AUC@3 px | MMA@3 px | Mean Matches |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Illumination `i` (225) | FP32 ONNX | 0.4694 | 0.871 | 57.78% | 91.56% | 97.78% | 62.08% | 63.59% | 478.1 |
| Illumination `i` (225) | **NX-5000-D016-M / NX-3000-D008-M PTQ** | **0.5465** | 0.980 | 55.11% | **92.00%** | **98.22%** | 60.95% | **68.94%** | 317.9 |
| Viewpoint `v` (235) | FP32 ONNX | 0.4548 | 0.949 | 27.66% | 69.79% | 80.43% | 39.67% | 58.90% | 402.1 |
| Viewpoint `v` (235) | **NX-5000-D016-M / NX-3000-D008-M PTQ** | **0.5641** | 1.093 | 22.13% | 63.40% | 77.45% | 35.56% | **64.13%** | 217.3 |
| **Overall `all` (460)** | **FP32 ONNX** | **0.4620** | **0.911** | **42.39%** | **80.43%** | **88.91%** | **50.53%** | **61.19%** | **439.3** |
| **Overall `all` (460)** | **NX-5000-D016-M / NX-3000-D008-M PTQ** | **0.5555** | **1.038** | **38.26%** | **77.39%** | **87.61%** | **47.88%** | **66.48%** | **266.5** |

Tensor-level fidelity (mean cosine similarity across all 552 test images): `semi` = `0.9598` (Stage 301 calibration sample `0.9784`, PSNR `32.26 dB`), `desc` = `0.7810` (Stage 301 calibration sample `0.9006`, PSNR `44.69 dB`). Both NX-5000-D016-M and NX-3000-D008-M produce identical quantized weights and HPatches metrics under BSTNNX 8.3.1.

## Verification Summary
- Passed both Python (`pybsnn_demo.py`) and C++ (`superpoint-c1200` / `superpoint-a1000`) on-board inference on NX-5000-D016-M and NX-3000-D008-M with identical top-5 keypoints and scores (`0.3980`, `0.3874`, `0.3827`, `0.3779`, `0.3704`).
