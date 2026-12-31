<h3 align="center">WorldState: Scalable Implicit Memory for Interactive Video World Models</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.34122">Paper</a> · <a href="https://ieen0.github.io/World-state/">Project Page</a>
</p>

## Check the demo inputs

```bash
python -m pip install numpy pillow
python inference.py --demo white_house --check-inputs
```

## 1. Choose a demo

Each demo loads a first frame, an English prompt, and a camera trajectory from [scene_inputs](scene_inputs/) and runs the Refiner. Complete [setup](#2-set-up-the-runtime-and-weights) before running the generation commands from the repository root.

All six videos use **1280 × 704** resolution at **16 fps**. The frame counts and durations below match the original demos.

| Scene | Command | Camera poses | Output frames | Duration |
|---|---|---:|---:|---:|
| White House | `python inference.py --demo white_house` | 353 | 352 | 22 s |
| Living Room | `python inference.py --demo living_room` | 465 | 464 | 29 s |
| Dining Room | `python inference.py --demo dining_room` | 481 | 480 | 30 s |
| Pool Villa | `python inference.py --demo pool_villa` | 465 | 464 | 29 s |
| Glacial Lake | `python inference.py --demo glacial_lake` | 529 | 528 | 33 s |
| Waterfall | `python inference.py --demo waterfall` | 561 | 560 | 35 s |

The script reads the number of poses N from the NPZ file and checks it against `total_frames` in [manifest.json](scene_inputs/manifest.json). The Refiner removes the conditioning frame at index 0. For White House, 353 poses yield 352 frames, or 22 seconds. The script handles the frame count automatically.

## 2. Set up the runtime and weights

The reference environment used Linux, Python 3.11.15, PyTorch 2.9.1, and CUDA 12.8. The original demos ran on a single NVIDIA GPU with over 70 GiB of free memory at startup. The minimum VRAM requirement has not been measured.

1. Install a [SANA-WM](https://github.com/NVlabs/Sana) Stage-1 compatible runtime with matching versions of PyTorch, Triton, FLA, and the CUDA extensions. Place the source tree containing `inference_video_scripts/` and `diffusion/` in `../compatible-runtime`.
2. Save the full WorldState checkpoint as `../worldstate_weights/worldstate.safetensors`.
3. Download the complete `vae/` and `refiner/` directories from [SANA-WM_bidirectional](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional). Keep the Refiner's own `text_encoder/` directory.
4. Download [Gemma 2 2B IT](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it) for the main model under its license terms. If your runtime does not support `SANA_GEMMA_PATH`, configure the same path in the runtime.

The runtime must provide `sana_gdn_blocks_triton` and `fused_cam_gdn`. It must also expose `SanaWMPipeline`, `RefinerSettings`, `GenerationParams`, `resize_and_center_crop`, and `transform_intrinsics_for_crop` through either `inference_video_scripts.wm.inference_sana_wm` or `inference_video_scripts.inference_sana_wm`.

### Expected paths

```text
../compatible-runtime/inference_video_scripts/
../compatible-runtime/diffusion/
../worldstate_weights/worldstate.safetensors
./inference.py
./native/cc_config_local.yaml
./models/gemma-2-2b-it/
./models/SANA-WM_bidirectional/vae/
./models/SANA-WM_bidirectional/refiner/text_encoder/
./scene_inputs/manifest.json
```

Install the additional Python packages in the runtime environment. Repeat the export commands in each new shell.

```bash
python -m pip install numpy pillow pyrallis imageio imageio-ffmpeg safetensors
export SANA_GEMMA_PATH="$PWD/models/gemma-2-2b-it"
export CUDA_VISIBLE_DEVICES=0
export SANA_USE_LIGER=0 SANA_USE_FLEX_ATTENTION=0 SANA_USE_FLEX_ATTENTION_CHUNK=0
export GDN_DISABLE_COMPILE=1 DISABLE_XFORMERS=1 SANA_GDN2_TORCH_CAM_PREP=1
```

## 3. Run one demo

```bash
# Validate the inputs on CPU with NumPy and Pillow
python inference.py --demo white_house --check-inputs

# Generate outputs/white_house.mp4
python inference.py --demo white_house
```

To override the defaults, use the flags below. Point `--vae-root` to the parent of `vae/` and `--refiner-root` to the directory containing `text_encoder/`.

```bash
python inference.py --demo white_house \
  --runtime-root ../compatible-runtime \
  --weights ../worldstate_weights/worldstate.safetensors \
  --vae-root ./models/SANA-WM_bidirectional \
  --refiner-root ./models/SANA-WM_bidirectional/refiner \
  --output outputs/white_house.mp4
```

## 4. Run all six demos on one GPU

```bash
for scene in white_house living_room dining_room pool_villa glacial_lake waterfall; do
  python inference.py --demo "$scene" || break
done
```

Each process loads the model separately and writes `outputs/<scene>.mp4`. Running the same scene again overwrites its output.

The demos use `chunk_flow_euler` with 60 steps, CFG 5, flow shift 8, seed 42, and 3 latent frames per block. The Refiner uses sink size 1, seed 42, a KV cache of up to 11 frames, and offloading. Results may vary across hardware and runtime versions.

## 5. Use custom inputs

Pass `--image`, `--camera`, and `--prompt` together. Omit `--refiner-root` to run only the base model. Use the following example with your own files in place of the Waterfall inputs.

```bash
python inference.py --image scene_inputs/waterfall.png \
  --camera scene_inputs/waterfall.npz --prompt "$(cat scene_inputs/waterfall.txt)" \
  --refiner-root models/SANA-WM_bidirectional/refiner --output outputs/custom.mp4
```

| Input | Format |
|---|---|
| First frame | 1280 × 704 RGB PNG |
| Prompt | English text, supplied directly or read from a TXT file |
| Camera poses | NPZ field `c2w`, shape `(N, 4, 4)`, camera-to-world transforms |
| Intrinsics | NPZ field `intrinsics`, shape `(N, 4)`, each row in pixel units ordered as `fx, fy, cx, cy` |

Choose N = 8k + 1 with k ≥ 1, within the sequence length supported by your runtime.

## 6. Evaluate on SANA-WM-Bench

Follow the [evaluation guide](EVALUATION.md) to download the official dataset and install the evaluation dependencies. Simple and Hard each contain 80 videos of 960 frames at 16 fps (60 seconds). If you already have the required videos, skip generation.

```bash
# Generation environment
python benchmark.py generate --split simple
python benchmark.py generate --split hard

# Evaluation environment
python benchmark.py evaluate --split simple
python benchmark.py evaluate --split hard
```

The evaluator writes separate summaries to `outputs/official/eval/simple_60s/worldstate.json` and `outputs/official/eval/hard_60s/worldstate.json`.

## Citation

If you use WorldState in your research, please cite [our paper](https://arxiv.org/abs/2612.34122).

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
