"""Generate a WorldState video from a first frame and a camera trajectory."""

import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="1280x704 RGB first frame")
    parser.add_argument("--camera", type=Path, help="Camera NPZ with N poses and intrinsics")
    parser.add_argument("--prompt", help="Text description for the video")
    parser.add_argument("--output", type=Path, help="Output MP4 path")
    parser.add_argument("--runtime-root", type=Path, default=Path("../compatible-runtime"))
    parser.add_argument("--weights", type=Path, default=Path("../worldstate_weights/worldstate.safetensors"),
                        help="WorldState safetensors file")
    parser.add_argument("--config", type=Path, default=Path("native/cc_config_local.yaml"))
    parser.add_argument("--demo", help="Scene ID from scene_inputs/manifest.json")
    parser.add_argument("--benchmark", action="store_true",
                        help="Use SANA-WM-Bench matrix intrinsics, crop and Refiner")
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs on CPU and exit")
    parser.add_argument("--refiner-root", type=Path, help="Refiner directory containing text_encoder/")
    parser.add_argument("--vae-root", type=Path, help="Model directory containing vae/")
    args = parser.parse_args()

    import numpy as np
    from PIL import Image

    default_output = Path("outputs/worldstate.mp4")
    if args.benchmark and args.demo:
        parser.error("--benchmark requires explicit inputs, not --demo")
    if args.demo:
        if any(x is not None for x in (args.image, args.camera, args.prompt)):
            parser.error("Use --demo or custom inputs separately")
        folder = Path(__file__).resolve().parent / "scene_inputs"
        cases = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["cases"]
        case = next((c for c in cases if c["id"] == args.demo), None)
        if case is None:
            parser.error("Choose one of " + ", ".join(c["id"] for c in cases))
        args.image = folder / case["image_path"]
        args.camera = folder / case["context_bundle"]
        args.prompt = (folder / case["prompt_path"]).read_text(encoding="utf-8").strip()
        if args.prompt != case["prompt"].strip():
            parser.error("Demo prompt differs from manifest")
        for key in ("image_path", "context_bundle"):
            if hashlib.sha256((folder / case[key]).read_bytes()).hexdigest() != case[key + "_sha256"]:
                parser.error(f"Demo input differs from manifest: {case[key]}")
        if args.output is None:
            args.output = Path("outputs") / (args.demo + ".mp4")
        if args.refiner_root is None:
            args.refiner_root = Path("models/SANA-WM_bidirectional/refiner")
    elif not (args.image and args.camera and args.prompt):
        parser.error("Provide --demo or all of --image, --camera and --prompt")
    if args.benchmark and not args.refiner_root:
        parser.error("--benchmark requires --refiner-root")
    refined = args.demo or args.benchmark
    args.output = args.output or default_output
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    if not args.benchmark and image.size != (1280, 704):
        parser.error("--image must be 1280x704 pixels")
    with np.load(args.camera, allow_pickle=False) as camera:
        c2w = camera["c2w"].astype(np.float32)
        intrinsics = camera["intrinsics"].astype(np.float32)
    if args.benchmark:
        if c2w.shape != (961, 4, 4) or intrinsics.shape != (961, 3, 3):
            parser.error("Expected 961 SANA-WM-Bench poses and calibration matrices")
        intrinsics = intrinsics[:, [0, 1, 0, 1], [0, 1, 2, 2]]
    num_frames = len(c2w)
    if num_frames < 9 or (num_frames - 1) % 8:
        parser.error("Expected N = 8k + 1 camera frames")
    if c2w.shape != (num_frames, 4, 4) or intrinsics.shape != (num_frames, 4):
        parser.error("Expected c2w (N,4,4) and intrinsics (N,4)")
    if not np.isfinite(c2w).all() or not np.isfinite(intrinsics).all():
        parser.error("Non-finite camera data")
    if args.demo:
        if num_frames != case["total_frames"] or case["fps"] != 16:
            parser.error("Demo frame count or FPS differs from manifest")
        print(f"{args.demo}: N={num_frames}, Refiner output={num_frames-1} frames, "
              f"{(num_frames-1)/16:g}s at 16 fps, {args.output}")
    if args.check_inputs:
        return
    if not args.weights.is_file():
        parser.error(f"WorldState weights not found: {args.weights}")
    if args.demo:
        with args.weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest not in {
            "fe459aca905d3881431aa8bc031d1c01c4e893fa64198c831bed3063aa07ab17",
            "8e593a05b50dc7472b88a7643c50f08207bbd62fbc18af0a87d5d2b3ac6818ac",
        }:
            parser.error("Demo requires a verified WorldState checkpoint. Check --weights")
    if args.refiner_root and not (args.refiner_root / "text_encoder").is_dir():
        parser.error("Check --refiner-root and its text_encoder/ subdirectory")

    sys.path.insert(1, str(args.runtime_root.resolve()))
    import imageio.v3 as iio
    import pyrallis
    import torch

    from load_model import build_pipeline
    from worldstate import plugin

    pipeline_module = "inference_video_scripts.wm.inference_sana_wm"
    try:
        runtime = import_module(pipeline_module)
    except ModuleNotFoundError as error:
        if error.name not in (pipeline_module, "inference_video_scripts.wm"):
            raise
        runtime = import_module("inference_video_scripts.inference_sana_wm")

    if refined:
        image, src, res, off = runtime.resize_and_center_crop(image)
        intrinsics = runtime.transform_intrinsics_for_crop(intrinsics, src, res, off)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    params = runtime.GenerationParams(
        num_frames=num_frames, fps=16, step=60, cfg_scale=5.0, flow_shift=8.0,
        seed=42, sampling_algo="chunk_flow_euler", num_frame_per_block=3,
    )
    config = pyrallis.parse(runtime.InferenceConfig, config_path=str(args.config), args=[])
    if args.vae_root:
        config.vae.vae_pretrained = str(args.vae_root)
    torch.manual_seed(42)
    pipeline = build_pipeline(runtime, config, args.weights, device="cuda",
                              refiner_root=args.refiner_root)
    if refined:
        pipeline.vae.to(pipeline.device)
    torch.manual_seed(42)
    plugin.set_pose_context(pipeline.model, c2w, torch.arange(0, num_frames, 8), allow_cfg_repeat=True)
    try:
        with torch.no_grad():
            result = pipeline.generate(image, args.prompt, c2w, intrinsics, params)
    finally:
        if pipeline.model is not None:
            plugin.clear_pose_context(pipeline.model)

    if refined and result["video"].shape != (num_frames - 1, 704, 1280, 3):
        raise RuntimeError("Unexpected Refiner output size or frame count")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.output, result["video"], fps=params.fps)


if __name__ == "__main__":
    main()
