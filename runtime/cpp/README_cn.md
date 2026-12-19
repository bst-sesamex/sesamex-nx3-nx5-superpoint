[English](./README.md) | 简体中文

# SuperPoint C++ 交叉编译与板端部署（C1200 & A1000）

主机编译请使用目标平台配套的 SDK 容器。以下各平台示例独立执行。在新终端中从仓库根目录开始，按目标平台加载一个 SDK 环境。

## SDK 交叉编译

```bash
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

编译生成的 AArch64 可执行文件会自动复制到 `../prebuild/superpoint-c1200` 与 `../prebuild/superpoint-a1000`（链接 `usr/lib64/libbsnnrt.so.0` 与 OpenCV 4.5.4）。

> 若板端 BSNN 运行时版本升级，请同步更新 `usr/include/bsnn.h` 与 `usr/lib64/libbsnnrt.so` 后重新编译。

## 板端运行（Aura C1200 / Kalos A1000）

在板端进入 `runtime/cpp` 目录：

```bash
# 运行默认双图特征匹配与关键点测速示例（自动识别平台）
./run_demo.sh

# 显式指定平台
./run_demo.sh c1200
./run_demo.sh a1000
```

或直接调用可执行文件：

```bash
# NX-5000-D016-M — 双图关键点提取与互最近邻（Mutual-NN）描述子匹配可视化
../prebuild/superpoint-c1200 \
  -i ../../test_data/image0.png \
  -i2 ../../test_data/image1.png \
  -m ../../model/c1200/superpoint-c1200 \
  -o ./output/superpoint_matches_c1200.jpg \
  -w 10 -n 100

# NX-3000-D008-M — 双图关键点提取与互最近邻（Mutual-NN）描述子匹配可视化
../prebuild/superpoint-a1000 \
  -i ../../test_data/image0.png \
  -i2 ../../test_data/image1.png \
  -m ../../model/a1000/superpoint-a1000 \
  -o ./output/superpoint_matches_a1000.jpg \
  -w 10 -n 100
```

## 命令行参数

| 参数 | 说明 |
| :--- | :--- |
| `-i <image>` | 输入图像路径 |
| `-i2 <image2>` | 可选第二张图像，用于互最近邻描述子匹配可视化 |
| `-m <model_dir>` | 模型目录或 `.meta` 文件路径 |
| `-o <output>` | 可选可视化结果图保存路径 |
| `-k <K>` | 最大关键点数（默认 `1000`） |
| `-r <radius>` | NMS 抑制半径（默认 `4`） |
| `-t <thresh>` | 关键点置信度阈值（默认 `0.005`） |
| `-w <W>` | 预热次数（默认 `5`） |
| `-n <N>` | 计时迭代次数（默认 `50`） |
| `--dump-feat <path>` | 可选导出 LGF1 格式特征文件（可直接供 LightGlue 使用） |
| `-q` | 静默模式（仅输出 `BENCH_SUMMARY`） |
| `-v` | 打印每轮耗时明细 |
