# WorldState · SANA-WM-Bench 官方评测

[官方评测说明](https://github.com/NVlabs/Sana/blob/e32b52075825e1a770aa3b4fec7f2bbfa28bc0c1/docs/sana-wm-bench.md) · [公开数据集](https://huggingface.co/datasets/Efficient-Large-Model/SANA-WM-Bench) · [WorldState 推理配置](README.md#2-准备环境和权重)

在 WorldState 仓库根目录运行。已有符合下表的 WorldState Refiner 视频时，完成第 1 步后可跳到第 3 步，评分不加载生成模型。六组展示视频的长度和轨迹不同，不能代替基准集。

| 分组 | 数据目录 | 成片目录 | 视频数 | 每条视频 |
|---|---|---|---:|---|
| Simple | `benchmark_v2_smooth_60s` | `outputs/bench/simple_60s/` | 80 | 960 帧，16 FPS，60 秒 |
| Hard | `benchmark_v2_hard_60s` | `outputs/bench/hard_60s/` | 80 | 960 帧，16 FPS，60 秒 |

两组共用 80 张首帧，各有一套相机轨迹。请分组报告结果。脚本使用 NVlabs 的评分程序，只在本仓库中处理输入、帧对齐、完整性检查和结果汇总。

## 1. 准备数据和官方评测环境

以下命令假设已安装与 GPU 匹配的 PyTorch、torchvision 及 FFmpeg。建议单独使用评测环境，避免评测依赖改变生成环境。首次运行需要联网下载 LPIPS、VBench 和 Pi3 权重，也可预先准备相应缓存。

```bash
git clone https://github.com/NVlabs/Sana.git ../Sana
git -C ../Sana checkout e32b52075825e1a770aa3b4fec7f2bbfa28bc0c1
git clone https://github.com/yyfz/Pi3.git ../Pi3
git -C ../Pi3 checkout a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99
export PYTHONPATH="$PWD/../Pi3:${PYTHONPATH:-}"

python -m pip install numpy pillow huggingface_hub accelerate safetensors \
  opencv-python plyfile scipy imageio imageio-ffmpeg tqdm decord lpips \
  vbench pyiqa==0.1.10 facexlib==0.3.0
python -c "from pi3.models.pi3 import Pi3; from pi3.utils.basic import load_images_as_tensor; from vbench import VBench; import lpips, decord"

hf download Efficient-Large-Model/SANA-WM-Bench --repo-type dataset \
  --revision 0e5279250e7a531b83ce4e9ee2870fab7003be0b --local-dir data/SANA-WM-Bench

python benchmark.py check --split simple
python benchmark.py check --split hard
```

仅检查数据时需要 NumPy 和 Pillow。每组应显示 80 张首帧、80 条轨迹和 400 对回访帧。脚本校验官方清单及轨迹元数据版本。自定义数据目录请在各阶段传入 `--data /path/to/SANA-WM-Bench`。

## 2. 用 WorldState 生成 160 条视频

切回生成环境，按 README 第 2 节准备兼容运行时、模型文件和环境变量，并额外安装 `python -m pip install decord`。生成需要 B4、VAE、文本编码器及 Refiner。仅下载本仓库和评测数据无法生成视频。

```bash
export CUDA_VISIBLE_DEVICES=0
python benchmark.py generate --split simple
python benchmark.py generate --split hard
```

每条视频使用 961 个输入位姿，自动读取原始相机内参矩阵并随首帧裁剪调整。固定分辨率 1280×704、60 步、CFG 5、flow shift 8、seed 42、每块 3 个 latent 帧。输出为 `<场景ID>_generated.mp4`。每个场景单独启动推理进程，完成后检查帧数、帧率及首中尾帧尺寸。

下载位置不同可传入 `--weights`、`--runtime-root`、`--vae-root` 和 `--refiner-root`。以下示例把一组生成任务分配给两张卡。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark.py generate --split simple --rank 0 --shards 2 &
CUDA_VISIBLE_DEVICES=1 python benchmark.py generate --split simple --rank 1 --shards 2 &
wait
```

重新运行会跳过格式检查通过的已有视频。更换模型或生成配置时，请为生成和评分指定同一个全新 `--videos` 根目录，避免混用结果。已存在的视频无法仅凭文件名和尺寸确认来源。

## 3. 调用官方评分程序

在评测环境运行。若已有视频，按表格放入对应子目录，或传入 `--videos /path/to/parent`，其下应有 `simple_60s/` 和 `hard_60s/`。只放原始成片，不能带水印、拼接对照画面或额外首帧。

```bash
export PYTHONPATH="$PWD/../Pi3:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
python benchmark.py evaluate --split simple
python benchmark.py evaluate --split hard
```

默认运行全部四类指标。脚本会检查每组 80 个场景的文件名、视频格式和各项结果是否齐全。Pi3 使用 `yyfz233/Pi3`，可用 `--pi3 /absolute/path/to/Pi3` 指定本地权重。官方 Sana 源码目录通过 `--sana` 指定，默认 `../Sana`，与用于生成的 `--runtime-root` 分开配置。

只评回访一致性和相机精度时，运行以下命令。每次给同一分组重新评分请使用新的 `--run` 目录，避免复用其他视频的缓存。评分目录通过符号链接引用原始视频，保留视频目录才能再次访问。

```bash
python benchmark.py evaluate --split simple --metrics revisit camera --run outputs/geometry
python benchmark.py evaluate --split hard --metrics revisit camera --run outputs/geometry
```

没有 GPU 时，可用 CPU 对已有成片单独评测回访一致性，仍需完整的 80 条视频。

```bash
python benchmark.py evaluate --split simple --metrics revisit --device cpu --run outputs/revisit_cpu
```

### 帧对齐

WorldState Refiner 已移除第 0 帧。成片帧号 0–959 对应原始轨迹 1–960。脚本保留原始数据，在评分目录中生成单独的元数据和相机文件。

- 每个场景按 `quality_score` 升序取前 5 对回访帧，两端帧号各减 1。
- 相机真值取 `c2w[1:961]`。Pi3 每 4 帧采样一次，共 240 个位姿。
- 两个官方脚本均显式使用 `--skip_first_frame no`，防止再丢一帧。含条件帧的 961 帧视频不适用。

## 4. 查看结果

每组成功完成后生成 `outputs/official/eval/<分组>/worldstate.json`，其中 `<分组>` 为 `simple_60s` 或 `hard_60s`。使用 `--run` 时替换路径中的 `outputs/official`。若官方脚本跳过了缺项，汇总检查会报错，请先查看对应的原始文件。

| 指标组 | 官方结果文件 | 汇报口径 |
|---|---|---|
| `revisit` | `revisit_consistency.json` | 每组 400 对，PSNR ↑、SSIM ↑、LPIPS ↓ |
| `camera` | `eval_poses.json` | 80 条视频的 RotErr（度）、TransErr_rel、CamMC_rel 均值，均越小越好 |
| `vbench` | `vbench_scores.json` | VBench Overall ↑ = quality_score × 100。total_score 仅用于诊断 |
| `temporal` | `temporal_degradation.json` | 每 10 秒一个窗口，共 6 个。Delta IQ = 首窗 IQ − 末窗 IQ |

这里使用公开版 SANA-WM-Bench 的 9 维 VBench 设置，包含 7 项质量指标、overall_consistency 和 temporal_style。早期 WorldState 8 维评测未包含 temporal_style。比较语义分数或总分时应使用相同配置。官方公开版评分脚本与历史实验版本也可能存在差异。
