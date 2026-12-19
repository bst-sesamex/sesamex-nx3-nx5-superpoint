[English](./README.md) | 简体中文

# SuperPoint 模型文件说明

本版 [统一测速结果](../README_cn.md) 与 [分包计时方法](../evaluator/README_cn.md) 使用同一测试流程。以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

NX-5000-D016-M 与 NX-3000-D008-M 平台模型包均由 BSTNNX 8.3.1（`weight_perchannel_kl`，`accuracy_level: 2`）基于归档浮点 ONNX 模型（`conversion/assets/superpoint/superpoint.onnx`，`1x3x480x640`，纯 CNN 单 NPU task、零 DSP 算子）量化编译生成。

- `c1200/superpoint-c1200`：
  - `superpoint.ModelGraph.bin`
  - `superpoint.ModelGraph.bin.txt`
  - `superpoint.meta`
  - `superpoint.sdag.bin`
  - `weights.bin`
- `a1000/superpoint-a1000`：
  - `superpoint.ModelGraph.bin`
  - `superpoint.ModelGraph.bin.txt`
  - `superpoint.meta`
  - `superpoint.sdag.bin`
  - `weights.bin`

## 模型规格
- 输入：`image`（`UINT8`、`RGB888P`、`WHD`、`640×480×3`，硬件 Prep 完成 BGR→RGB 与 `/256`）
- 输出：
  - `semi`：`INT8`、`DWH`、`size=[65, 80, 60, 1]`、`pitch=[80, 80, 60, 1]`、`scale=0.125`
  - `desc`：`INT8`、`DWH`、`size=[256, 80, 60, 1]`、`pitch=[256, 80, 60, 1]`、`scale=0.0078125`
- NPU 显存占用：总计 `4.30 MB`（权重 `1.29 MB`，中间激活 `0.59 MB`）。

## 推理性能（Aura C1200）
C++ 延迟为板端单调时钟下预热 10 轮后连续 100 轮 `run+wait` 中位数（`libbsnnrt.so v0.13.0`、`fw master-v8.0.0`）。

| 模型 | C++ NPU FPS | C++ NPU 耗时 | C++ 端到端耗时 | Queue / Sync FPS (`bsnn_sample_internal`) |
| :--- | :--- | :--- | :--- | :--- |
| superpoint | 286.78 | 3.49 ms | 22.93 ms (43.61 FPS) | 307.87 / 231.63 |

## 推理性能（Kalos A1000）
C++ 延迟为 NX-3000-D008-M 板端单调时钟下预热 10 轮后连续 100 轮 `run+wait` 中位数（`libbsnnrt.so v0.13.0`、`fw master-v8.0.0`）。

| 模型 | C++ NPU FPS | C++ NPU 耗时 | C++ 端到端耗时 | Queue / Sync FPS (`bsnn_sample_internal`) |
| :--- | :--- | :--- | :--- | :--- |
| superpoint | 213.56 | 4.68 ms | 106.92 ms (9.35 FPS) | 382.65 / 222.15 |
