English | [简体中文](./README_cn.md)

# SuperPoint C++ Cross-Compilation & Deployment (C1200 & A1000)

Use the SDK container supplied for the target platform. Run platform examples separately, starting in a fresh shell at the repository root and loading only the target SDK environment.

## SDK Cross-Compilation

```bash
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

Compiled AArch64 binaries are automatically copied to `../prebuild/superpoint-c1200` and `../prebuild/superpoint-a1000` (linked against bundled `usr/lib64/libbsnnrt.so.0` and OpenCV 4.5.4).

> Always recompile when upgrading the board BSNN runtime so `usr/include/bsnn.h` matches the on-board `libbsnnrt.so`.

## On-Board Execution (Aura C1200 / Kalos A1000)

Enter `runtime/cpp`:

```bash
# Run default pair-matching + keypoint benchmark demo (auto-detects platform)
./run_demo.sh

# Explicitly specify platform
./run_demo.sh c1200
./run_demo.sh a1000
```

Or invoke the binary directly:

```bash
# NX-5000-D016-M — Two-image keypoint detection + mutual-NN matching visualization
../prebuild/superpoint-c1200 \
  -i ../../test_data/image0.png \
  -i2 ../../test_data/image1.png \
  -m ../../model/c1200/superpoint-c1200 \
  -o ./output/superpoint_matches_c1200.jpg \
  -w 10 -n 100

# NX-3000-D008-M — Two-image keypoint detection + mutual-NN matching visualization
../prebuild/superpoint-a1000 \
  -i ../../test_data/image0.png \
  -i2 ../../test_data/image1.png \
  -m ../../model/a1000/superpoint-a1000 \
  -o ./output/superpoint_matches_a1000.jpg \
  -w 10 -n 100
```

## CLI Options

| Flag | Description |
| :--- | :--- |
| `-i <image>` | Input image path |
| `-i2 <image2>` | Optional second image for mutual-NN descriptor matching visualization |
| `-m <model_dir>` | Model package directory or `.meta` file path |
| `-o <output>` | Optional annotated output image path |
| `-k <K>` | Max keypoints to keep (default: `1000`) |
| `-r <radius>` | NMS radius in pixels (default: `4`) |
| `-t <thresh>` | Keypoint detection threshold (default: `0.005`) |
| `-w <W>` | Warmup iterations before timing (default: `5`) |
| `-n <N>` | Timed iterations (default: `50`) |
| `--dump-feat <path>` | Optional LGF1 feature file dump (directly compatible with LightGlue) |
| `-q` | Quiet benchmark mode (print `BENCH_SUMMARY` only) |
| `-v` | Print per-iteration latency breakdown |
