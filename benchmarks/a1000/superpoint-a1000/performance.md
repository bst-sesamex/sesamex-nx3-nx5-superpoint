# superpoint · `superpoint-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `superpoint`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **4.329 ms** (rounds: 4.329, 4.328, 4.330 ms, 50 inferences per round) |
| Equivalent rate | **230.99 FPS** |
| Probe latency | 4.356 ms |
| NPU memory | 4.3 MiB (weights 1.3 MiB, internal 0.6 MiB, I/O 2.4 MiB) |
| Stability | 1084 inferences in 5.00 s, 0 failures |
| Model UID | `0xb5cf58d1` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 640 × 480 × 3 × 1 | UINT8 | WHD |
| out 0 | 65 × 80 × 60 × 1 | INT8 | DWH |
| out 1 | 256 × 80 × 60 × 1 | INT8 | DWH |

## Package

Directory `model/a1000/superpoint-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superpoint.ModelGraph.bin` | 40 | `ecf7a9d46ae202a3c0bf9348d6d9ff06ff2a4f7f856bcb307cdc8760ad85ef0d` |
| `superpoint.ModelGraph.bin.txt` | 492 | `abcee167302ef10b552c2a6acd4b7eeba333941cdafae7c505a61c614d972545` |
| `superpoint.meta` | 7,913 | `6327750a030fa02ff2a548c403501953ef02c3d63c1e793dbd91283df2f0174e` |
| `superpoint.sdag.bin` | 3,072 | `3321ff1b0846c86987dabf946bdbf93eab87ab3e1c79075c5e179391c0ba647c` |
| `weights.bin` | 1,350,720 | `5b8621bc602d923f0c144fd629a7d03f8d7eace575579058750288d4857f471d` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/superpoint-a1000
```
