English | [简体中文](./README_cn.md)

# SuperPoint Model Files

See [current performance](../README.md) and [the per-package protocol](../evaluator/README.md). The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

The NX-5000-D016-M and NX-3000-D008-M model packages are compiled with BSTNNX 8.3.1 (`weight_perchannel_kl`, `accuracy_level: 2`) from the repository's bundled float ONNX model (`conversion/assets/superpoint/superpoint.onnx`, `1x3x480x640`, pure CNN with 1 NPU task and zero DSP ops).

- `c1200/superpoint-c1200`:
  - `superpoint.ModelGraph.bin`
  - `superpoint.ModelGraph.bin.txt`
  - `superpoint.meta`
  - `superpoint.sdag.bin`
  - `weights.bin`
- `a1000/superpoint-a1000`:
  - `superpoint.ModelGraph.bin`
  - `superpoint.ModelGraph.bin.txt`
  - `superpoint.meta`
  - `superpoint.sdag.bin`
  - `weights.bin`

## Model Specifications
- Input: `image` (`UINT8`, `RGB888P`, `WHD`, `640×480×3`, on-chip Prep BGR→RGB + `/256`)
- Outputs:
  - `semi`: `INT8`, `DWH`, `size=[65, 80, 60, 1]`, `pitch=[80, 80, 60, 1]`, `scale=0.125`
  - `desc`: `INT8`, `DWH`, `size=[256, 80, 60, 1]`, `pitch=[256, 80, 60, 1]`, `scale=0.0078125`
- Memory footprint: `4.30 MB` total NPU allocation (`1.29 MB` weights, `0.59 MB` intermediate buffer).

## Inference Performance (Aura C1200)
Latency is the median of 100 post-warmup C++ `run+wait` calls measured with a board-side monotonic clock (`libbsnnrt.so v0.13.0`, `fw master-v8.0.0`).

| Model | C++ NPU FPS | C++ NPU Latency | C++ E2E Latency | Queue / Sync FPS (`bsnn_sample_internal`) |
| :--- | :--- | :--- | :--- | :--- |
| superpoint | 286.78 | 3.49 ms | 22.93 ms (43.61 FPS) | 307.87 / 231.63 |

## Inference Performance (Kalos A1000)
Latency is the median of 100 post-warmup C++ `run+wait` calls measured with a board-side monotonic clock on NX-3000-D008-M (`libbsnnrt.so v0.13.0`, `fw master-v8.0.0`).

| Model | C++ NPU FPS | C++ NPU Latency | C++ E2E Latency | Queue / Sync FPS (`bsnn_sample_internal`) |
| :--- | :--- | :--- | :--- | :--- |
| superpoint | 213.56 | 4.68 ms | 106.92 ms (9.35 FPS) | 382.65 / 222.15 |
