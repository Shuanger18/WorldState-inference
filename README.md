<h3 align="center">WorldState: Scalable Implicit Memory for Interactive Video World Models</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.34122">Paper</a> · <a href="https://ieen0.github.io/World-state/">Project Page</a>
</p>

## 快速检查输入

```bash
python -m pip install numpy pillow
python inference.py --demo white_house --check-inputs
```

## 1. 选择示例

每条 `--demo` 命令都会自动加载对应的 PNG、TXT 和 NPZ，并启用 Refiner。以下帧数和时长来自原始演示成片。所有示例均为 1280×704、16 fps。命令在完成第 2 节配置后从项目根目录执行。

| 场景 | 运行命令 | 轨迹总帧 N | MP4 帧数 | 时长 |
|---|---|---:|---:|---:|
| 白色住宅 | `python inference.py --demo white_house` | 353 | 352 | 22 秒 |
| 客厅 | `python inference.py --demo living_room` | 465 | 464 | 29 秒 |
| 餐厅 | `python inference.py --demo dining_room` | 481 | 480 | 30 秒 |
| 泳池别墅 | `python inference.py --demo pool_villa` | 465 | 464 | 29 秒 |
| 冰川湖 | `python inference.py --demo glacial_lake` | 529 | 528 | 33 秒 |
| 瀑布 | `python inference.py --demo waterfall` | 561 | 560 | 35 秒 |

程序从 NPZ 读取 N，传入 `GenerationParams.num_frames`，并和 [manifest.json](scene_inputs/manifest.json) 的 `total_frames` 核对。第 0 帧是条件图。Refiner 去掉这一帧，输出第 1 至 N−1 帧。以白色住宅为例，轨迹有 353 个位姿，成片为 352 ÷ 16 = 22 秒。无需手动减一或补到 961 帧。

## 2. 准备环境和权重

在 Linux 和 NVIDIA GPU 环境运行。参考环境为 Python 3.11.15、PyTorch 2.9.1、CUDA 12.8。原始演示在单卡可用显存超过 70 GiB 时启动，最低显存需求未测定。

1. 准备与 [SANA-WM](https://github.com/NVlabs/Sana) Stage-1 兼容的推理环境，按其版本安装 PyTorch、Triton、FLA 及 CUDA 扩展。将包含 `inference_video_scripts/` 和 `diffusion/` 的源码目录放到 `../compatible-runtime`。需提供 `sana_gdn_blocks_triton`、`fused_cam_gdn`，以及 `inference_video_scripts.wm.inference_sana_wm` 或 `inference_video_scripts.inference_sana_wm` 下的 `SanaWMPipeline`、`RefinerSettings`、`GenerationParams`、`resize_and_center_crop`、`transform_intrinsics_for_crop`。仅安装下方 Python 包无法替代该运行时。
2. 将完整 B4 权重保存为 `../worldstate_weights/B4.safetensors`。
3. 从 [SANA-WM_bidirectional](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional) 准备完整的 `vae/` 和 `refiner/`，保留 Refiner 自带的 `text_encoder/`。另备主模型使用的 [Gemma 2 2B IT](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it)，按模型许可下载。以下命令使用支持 `SANA_GEMMA_PATH` 的运行时，其他版本请在运行时中指定相同目录。

```text
../compatible-runtime/inference_video_scripts/
../worldstate_weights/B4.safetensors
./inference.py
./native/cc_config_local.yaml
./models/gemma-2-2b-it/
./models/SANA-WM_bidirectional/vae/
./models/SANA-WM_bidirectional/refiner/text_encoder/
./scene_inputs/manifest.json
```

在项目根目录执行，换终端后重新设置环境变量。

```bash
python -m pip install numpy pillow pyrallis imageio imageio-ffmpeg safetensors
export SANA_GEMMA_PATH="$PWD/models/gemma-2-2b-it"
export CUDA_VISIBLE_DEVICES=0
export SANA_USE_LIGER=0 SANA_USE_FLEX_ATTENTION=0 SANA_USE_FLEX_ATTENTION_CHUNK=0
export GDN_DISABLE_COMPILE=1 DISABLE_XFORMERS=1 SANA_GDN2_TORCH_CAM_PREP=1
```

## 3. 跑一个示例

```bash
# 只检查输入，CPU 即可，依赖 numpy 和 pillow
python inference.py --demo white_house --check-inputs

# 完整生成，默认输出 outputs/white_house.mp4
python inference.py --demo white_house
```

路径不同时可以显式指定。VAE 参数指向含有 `vae/` 的父目录，Refiner 参数指向含有 `text_encoder/` 的目录。

```bash
python inference.py --demo white_house \
  --runtime-root ../compatible-runtime \
  --weights ../worldstate_weights/B4.safetensors \
  --vae-root ./models/SANA-WM_bidirectional \
  --refiner-root ./models/SANA-WM_bidirectional/refiner \
  --output outputs/white_house.mp4
```

## 4. 在同一张卡上依次生成六个示例

```bash
for scene in white_house living_room dining_room pool_villa glacial_lake waterfall; do
  python inference.py --demo "$scene" || break
done
```

每个进程单独加载模型，保存到 `outputs/<场景名>.mp4`。重复执行会覆盖同名文件。采样器为 `chunk_flow_euler`，60 步，CFG 5，flow shift 8，seed 42，每块 3 个 latent 帧。Refiner 使用 sink size 1、seed 42、KV 最大 11 帧并启用 offload。不同运行时或硬件可能产生数值差异。

## 5. 自定义输入

使用同名 PNG、TXT、NPZ 替换下面的路径。PNG 为 1280×704，TXT 为英文提示词，NPZ 的 `c2w` 为相机到世界的变换矩阵 (N,4,4)，`intrinsics` 为 (N,4)，每行按像素排列为 fx、fy、cx、cy。N 满足 8k+1，另需符合运行时的长度限制。使用自定义参数时不传 `--demo`，省略 `--refiner-root` 则仅运行基础模型。

```bash
python inference.py --image scene_inputs/waterfall.png \
  --camera scene_inputs/waterfall.npz --prompt "$(cat scene_inputs/waterfall.txt)" \
  --refiner-root models/SANA-WM_bidirectional/refiner --output outputs/custom.mp4
```

## 6. SANA-WM-Bench 官方评测

[完整评测指南](EVALUATION.md) 包含官方数据集下载、环境安装、分卡生成、帧对齐和指标说明。Simple 和 Hard 各 80 条，每条 960 帧、16 FPS、60 秒。完成指南中的环境与数据准备后，在对应环境中运行以下命令。已有符合要求的成片可跳过生成。

```bash
# 生成环境
python benchmark.py generate --split simple
python benchmark.py generate --split hard

# 评测环境
python benchmark.py evaluate --split simple
python benchmark.py evaluate --split hard
```

结果分别写入 `outputs/official/eval/simple_60s/worldstate.json` 和 `outputs/official/eval/hard_60s/worldstate.json`。

## 📚 引用

如果我们的工作对您的研究有所帮助，欢迎引用[我们的论文](https://arxiv.org/abs/2612.34122)。

```bibtex
@misc{nie2026worldstatescalableimplicitmemory,
      title={WorldState: Scalable Implicit Memory for Interactive Video World Models}, 
      author={Wenbo Nie and Xuanyang Zhang and Lehan He and Wei Cheng and Xianfang Zeng and Gang Yu and Lv Sheng},
      year={2026},
      eprint={2612.34122},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.34122},
}
```
