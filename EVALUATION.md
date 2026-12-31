# WorldState evaluation on SANA-WM-Bench

[Official protocol](https://github.com/NVlabs/Sana/blob/e32b52075825e1a770aa3b4fec7f2bbfa28bc0c1/docs/sana-wm-bench.md) · [Dataset](https://huggingface.co/datasets/Efficient-Large-Model/SANA-WM-Bench) · [WorldState setup](README.md#2-set-up-the-runtime-and-weights)

Run the commands from the WorldState repository root. If you already have WorldState Refiner videos in the format below, go from step 1 directly to step 3. Scoring does not load the generation model. The six demos use different trajectories and durations and cannot substitute for the benchmark videos.

| Split | Dataset directory | Video directory | Videos | Per video |
|---|---|---|---:|---|
| Simple | `benchmark_v2_smooth_60s` | `outputs/bench/simple_60s/` | 80 | 960 frames at 16 fps, 60 s |
| Hard | `benchmark_v2_hard_60s` | `outputs/bench/hard_60s/` | 80 | 960 frames at 16 fps, 60 s |

The two splits share 80 first frames but use different camera trajectories. Report them separately. The WorldState script prepares inputs, aligns frames, checks completeness, and summarizes scores from the NVlabs evaluators.

## 1. Prepare the dataset and evaluation environment

Install FFmpeg and GPU-compatible versions of PyTorch and torchvision first. A separate evaluation environment keeps these dependencies isolated from generation. The first run downloads LPIPS, VBench, and Pi3 weights unless you have already populated the caches.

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

After downloading the data, you can run the input checks with just NumPy and Pillow. Each split should report 80 images, 80 trajectories, and 400 revisit pairs. The script checks the official manifest and trajectory metadata against the pinned dataset revision. For a custom dataset location, pass `--data /path/to/SANA-WM-Bench` at every stage.

## 2. Generate 160 videos

Switch to the generation environment and follow the [setup instructions](README.md#2-set-up-the-runtime-and-weights). Install Decord with `python -m pip install decord`. Generation requires the compatible runtime, `../worldstate_weights/worldstate.safetensors`, the VAE, text encoder, and Refiner.

```bash
export CUDA_VISIBLE_DEVICES=0
python benchmark.py generate --split simple
python benchmark.py generate --split hard
```

Each scene uses 961 input poses. The script adjusts the camera intrinsics for the first-frame crop. Generation uses 1280 × 704 resolution, 60 steps, CFG 5, flow shift 8, seed 42, and 3 latent frames per block. Each scene runs in its own process and produces `<scene_id>_generated.mp4`. The script checks the frame count, frame rate, and dimensions of the first, middle, and last frames.

Override the default paths with `--weights`, `--runtime-root`, `--vae-root`, and `--refiner-root`. To distribute a split across two GPUs, run both shards and wait for them to finish.

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark.py generate --split simple --rank 0 --shards 2 &
CUDA_VISIBLE_DEVICES=1 python benchmark.py generate --split simple --rank 1 --shards 2 &
wait
```

Rerunning generation skips existing videos that pass the format checks. When changing models or generation settings, use a fresh `--videos` directory and pass it to both generation and scoring. File names and dimensions alone cannot identify which model produced a video.

## 3. Run the official evaluators

Switch to the evaluation environment. Place existing videos in the directories shown above, or pass `--videos /path/to/parent` with `simple_60s/` and `hard_60s/` underneath. Use original outputs without watermarks, comparison panels, or an extra conditioning frame.

```bash
export PYTHONPATH="$PWD/../Pi3:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
python benchmark.py evaluate --split simple
python benchmark.py evaluate --split hard
```

By default, the script runs all four metric families. It checks the file names, video formats, and results for all 80 scenes in each split. Pi3 defaults to `yyfz233/Pi3`. To use local weights, pass `--pi3 /absolute/path/to/Pi3`. The official evaluator checkout defaults to `--sana ../Sana`. Configure the generation runtime separately with `--runtime-root`.

For revisit consistency and camera accuracy alone, use the commands below. Choose a fresh `--run` directory each time you rescore the same split to prevent stale cache reuse. Keep the source videos in place because the evaluation directory links to them.

```bash
python benchmark.py evaluate --split simple --metrics revisit camera --run outputs/geometry
python benchmark.py evaluate --split hard --metrics revisit camera --run outputs/geometry
```

For CPU-only scoring, select revisit consistency. You still need all 80 videos from the split.

```bash
python benchmark.py evaluate --split simple --metrics revisit --device cpu --run outputs/revisit_cpu
```

### Frame alignment

The WorldState Refiner removes frame 0. Output frames 0–959 correspond to source poses 1–960. The script writes aligned copies of the metadata and camera files in the run directory and leaves the dataset unchanged.

- For each scene, sort revisit pairs by ascending `quality_score`, keep the first five, and subtract one from both frame indices.
- Use `c2w[1:961]` as the ground truth. Pi3 samples every fourth frame for a total of 240 poses.
- Both official scripts receive `--skip_first_frame no` to avoid dropping another frame. This workflow expects refined videos with 960 frames.

## 4. Read the results

A successful run writes `outputs/official/eval/<split>/worldstate.json`, where `<split>` is `simple_60s` or `hard_60s`. A custom `--run` replaces `outputs/official`. If the completeness check fails, inspect the corresponding raw output files.

| Metric family | Official output | Reporting convention |
|---|---|---|
| `revisit` | `revisit_consistency.json` | 400 pairs per split. PSNR ↑, SSIM ↑, LPIPS ↓ |
| `camera` | `eval_poses.json` | Mean RotErr (degrees), TransErr_rel, and CamMC_rel over 80 videos. Lower is better |
| `vbench` | `vbench_scores.json` | VBench Overall ↑ = quality_score × 100. Use total_score only for diagnostics |
| `temporal` | `temporal_degradation.json` | Six 10-second windows. Delta IQ = first-window IQ − last-window IQ |

The public SANA-WM-Bench protocol uses nine VBench dimensions, including seven quality dimensions, `overall_consistency`, and `temporal_style`. Earlier WorldState runs used eight dimensions and omitted `temporal_style`. Compare semantic and total scores only across matching configurations. The public evaluation scripts may also differ from those used in earlier experiments.
