"""Generate and score WorldState Refiner videos on the public SANA-WM-Bench."""

import argparse
import copy
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPLITS = {"simple": "smooth_60s", "hard": "hard_60s"}
# Official manifest and trajectory metadata, dataset revision 0e527925.
DATA = {
    "simple": (
        "21b2e821fb1b7df6c1e394e9016737bddfa93c2108177fed0f26cb6051e0a84f",
        "c00f8a02949596f8dbf40e6eebcad6517abe1458cd861ee00fde2f5fa52358bd",
    ),
    "hard": (
        "8856504c0419d7c1307644253b1acbb923509b51a607c5023e01930a80ed3895",
        "e816e7e2f9f6bb2ceac8aa18b9d4da0b113b9ee9733521a13d57280426f03835",
    ),
}
TEMPORAL = ["subject_consistency", "background_consistency", "temporal_flickering", "imaging_quality"]
DIMS = TEMPORAL + [
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "overall_consistency",
    "temporal_style",
]
METRICS = ("revisit", "camera", "vbench", "temporal")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_split(root, split):
    folder = root / ("benchmark_v2_" + SPLITS[split])
    manifest = folder / "sanawm_export_v2/run_manifest.jsonl"
    metadata = folder / "scene_trajectories_v2.json"
    for path, digest in zip((manifest, metadata), DATA[split]):
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            f"Unexpected {path}. Download benchmark revision 0e527925.",
        )
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    return rows, read(metadata)


def align(root, rows, meta, folder):
    """Write fresh evaluation-only copies. Refiner output t uses source pose t+1."""
    meta = copy.deepcopy(meta)
    export = folder / "sanawm_export_v2"
    export.mkdir(parents=True, exist_ok=True)
    prompts = {row["id"]: row["prompt"] for row in rows}
    for scene in meta["scenes"]:
        scene["prompt"] = prompts[scene["scene_id"]]
        pairs = sorted(scene["evaluation_pairs"], key=lambda p: p.get("quality_score", 999))[:5]
        require(len(pairs) == 5, scene["scene_id"])
        for pair in pairs:
            for key in ("frame_a", "frame_b"):
                require(1 <= pair[key] <= 960, f"Invalid source frame: {pair[key]}")
                pair[key] -= 1
        scene["evaluation_pairs"] = pairs
    manifest = export / "run_manifest.jsonl"
    with manifest.open("w") as stream:
        for row in rows:
            source = root / row["camera_path"]
            with np.load(source, allow_pickle=False) as camera:
                poses, intr = camera["c2w"], camera["intrinsics"]
            require(
                poses.shape == (961, 4, 4)
                and intr.shape == (961, 3, 3)
                and np.isfinite(poses).all()
                and np.isfinite(intr).all(),
                str(source),
            )
            path = export / (row["id"] + ".npz")
            np.savez(path, c2w=poses[1:])
            aligned = dict(
                row,
                camera_path=str(path.resolve()),
                sanawm_frames=960,
                expected_video_frames=960,
                source_frame_offset=1,
            )
            stream.write(json.dumps(aligned) + "\n")
    metadata = folder / "scene_trajectories_v2.json"
    write(metadata, meta)
    return manifest, metadata


def check_video(path):
    from decord import VideoReader

    video = VideoReader(str(path), num_threads=1)
    require(
        len(video) == 960
        and abs(video.get_avg_fps() - 16) < 0.01
        and all(tuple(video[i].shape) == (704, 1280, 3) for i in (0, 479, 959)),
        f"Expected 960 frames, 1280x704, 16 fps: {path}",
    )


def generate(args, rows, videos):
    videos.mkdir(parents=True, exist_ok=True)
    if args.shards > len(rows):
        raise ValueError("At most 80 generation shards are supported")
    for row in rows[args.rank :: args.shards]:
        dest = videos / (row["id"] + "_generated.mp4")
        if dest.exists():
            check_video(dest)
            continue
        tmp = dest.with_suffix(".partial.mp4")
        cmd = [
            sys.executable,
            ROOT / "inference.py",
            "--benchmark",
            "--image",
            args.data / row["image_path"],
            "--prompt",
            row["prompt"].strip(),
            "--camera",
            args.data / row["camera_path"],
            "--output",
            tmp,
            "--refiner-root",
            args.refiner_root,
            "--runtime-root",
            args.runtime_root,
            "--weights",
            args.weights,
            "--vae-root",
            args.vae_root,
        ]
        print("Generating", dest, flush=True)
        subprocess.run(cmd, check=True)
        check_video(tmp)
        tmp.replace(dest)


def check_vbench(folder, dims, ids):
    for dim in dims:
        files = [folder / f"eval_{dim}{suffix}_eval_results.json" for suffix in ("", "_" + dim)]
        path = next((p for p in files if p.exists()), None)
        require(path, f"Missing {dim} scores in {folder}")
        value, records = read(path)[dim]
        names = {Path(r["video_path"]).name.removesuffix("_generated.mp4") for r in records}
        require(
            names == ids
            and len(records) == len(ids)
            and math.isfinite(value)
            and all(math.isfinite(float(r["video_results"])) for r in records),
            str(path),
        )


def summarize(folder, metrics, ids):
    scores = {}
    if "revisit" in metrics:
        result = read(folder / "revisit_consistency.json")
        summary = result["summary"]
        require(
            set(result["per_scene"]) == ids
            and summary["n_total_pairs"] == 400
            and summary["n_lpips_pairs"] == 400,
            "Incomplete revisit results",
        )
        for sid, row in result["per_scene"].items():
            require(
                len(row["pairs"]) == 5
                and all(math.isfinite(p[k]) for p in row["pairs"] for k in ("psnr", "ssim", "lpips")),
                f"Incomplete pairs: {sid}",
            )
        for k in ("psnr", "ssim", "lpips"):
            scores[k] = summary["overall_mean_" + k]
    if "camera" in metrics:
        poses = read(folder / "eval_poses.json")
        require(
            set(poses) == ids
            and all(
                r["n_frames"] == 240 and r["RotErr_unit"] == "deg" and r["skip_first_frame"] is False
                for r in poses.values()
            ),
            "Incomplete Pi3 results",
        )
        for k in ("RotErr", "TransErr_rel", "CamMC_rel"):
            scores[k] = statistics.mean(row[k] for row in poses.values())
    if "vbench" in metrics:
        result = read(folder / "vbench_scores.json")
        require(set(result["raw_scores"]) == set(DIMS), "Expected all nine VBench dimensions")
        check_vbench(folder, DIMS, ids)
        scores["VBench Overall"] = 100 * result["quality_score"]
    if "temporal" in metrics:
        result = read(folder / "temporal_degradation.json")
        require(len(result["windows"]) == 6, "Expected six temporal windows")
        for window, values in result["windows"].items():
            require(all(math.isfinite(values[k]) for k in TEMPORAL), window)
            check_vbench(folder / "temporal/temporal_results" / window, TEMPORAL, ids)
        scores["Delta IQ"] = result["trend"]["imaging_quality"]["degradation"]
    require(all(math.isfinite(x) for x in scores.values()), "Invalid metric")
    return scores


def evaluate(args, videos, rows, meta):
    ids = {row["id"] for row in rows}
    tools = args.sana.resolve() / "tools/metrics/sana_wm"
    split = args.split + "_60s"
    run = args.run.resolve()
    method = run / split
    out = run / "eval" / split
    require(
        not method.exists() and not out.exists(),
        f"Use a fresh --run directory for {split}, already present in {run}",
    )
    if "camera" in args.metrics:
        require((tools / "eval_benchmark_poses.py").is_file(), f"Missing pose evaluator: {tools}")
    if set(args.metrics) - {"camera"}:
        require((tools / "eval_unified.py").is_file(), f"Missing unified evaluator: {tools}")
    require(
        {p.name for p in videos.glob("*.mp4")} == {i + "_generated.mp4" for i in ids},
        f"Expected exactly 80 matching videos in {videos}",
    )
    for index, path in enumerate(sorted(videos.glob("*.mp4")), 1):
        check_video(path)
        if index % 10 == 0:
            print(f"{split}: checked {index}/80", flush=True)
    print("Validated 80 videos", flush=True)
    method.mkdir(parents=True)
    for path in videos.glob("*.mp4"):
        (method / path.name).symlink_to(path.resolve())
    manifest, metadata = align(args.data, rows, meta, run / "aligned" / split)
    out.mkdir(parents=True)
    common = [m for m in args.metrics if m != "camera"]
    if common:
        subprocess.run(
            [
                sys.executable,
                tools / "eval_unified.py",
                "--method_dir",
                run,
                "--split",
                split,
                "--benchmark_meta",
                metadata,
                "--metrics",
                *common,
                "--device",
                args.device,
                "--ref_fps",
                "16",
                "--max_pairs",
                "5",
                "--revisit_lpips",
                "--window_sec",
                "10",
                "--skip_first_frame",
                "no",
                "--vbench_dims",
                *DIMS,
            ],
            cwd=args.sana,
            check=True,
        )
    if "camera" in args.metrics:
        subprocess.run(
            [
                sys.executable,
                tools / "eval_benchmark_poses.py",
                "--result_folder",
                method,
                "--manifest",
                manifest,
                "--output",
                out / "eval_poses.json",
                "--pi3_ckpt",
                args.pi3,
                "--interval",
                "4",
                "--batch_size",
                "1",
                "--skip_first_frame",
                "no",
            ],
            cwd=args.sana,
            check=True,
        )
    scores = summarize(out, args.metrics, ids)
    write(out / "worldstate.json", {"split": split, "videos": 80, "frames": 960, "fps": 16, "scores": scores})
    print(out / "worldstate.json", scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "generate", "evaluate"))
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--data", type=Path, default=Path("data/SANA-WM-Bench"))
    p.add_argument("--videos", type=Path, default=Path("outputs/bench"))
    p.add_argument("--run", type=Path, default=Path("outputs/official"))
    p.add_argument("--sana", type=Path, default=Path("../Sana"))
    p.add_argument("--pi3", default="yyfz233/Pi3", help="HF model ID or absolute path")
    p.add_argument("--metrics", choices=METRICS, nargs="+", default=METRICS)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--runtime-root", default="../compatible-runtime")
    p.add_argument("--weights", default="../worldstate_weights/worldstate.safetensors")
    p.add_argument("--vae-root", default="models/SANA-WM_bidirectional")
    p.add_argument("--refiner-root", default="models/SANA-WM_bidirectional/refiner")
    args = p.parse_args()
    if args.device == "cpu" and (args.action != "evaluate" or set(args.metrics) != {"revisit"}):
        p.error("CPU scoring is supported with evaluate --metrics revisit")
    if not 0 <= args.rank < args.shards:
        p.error("Expected 0 <= rank < shards")
    rows, meta = load_split(args.data, args.split)
    videos = args.videos / (args.split + "_60s")
    if args.action == "generate":
        generate(args, rows, videos)
    elif args.action == "evaluate":
        evaluate(args, videos, rows, meta)
    else:
        from tempfile import TemporaryDirectory

        from PIL import Image

        with TemporaryDirectory() as temp:
            align(args.data, rows, meta, Path(temp))
        for row in rows:
            with Image.open(args.data / row["image_path"]) as image:
                image.verify()
        print(f"{args.split}: 80 images, 80 trajectories, 400 revisit pairs OK")


if __name__ == "__main__":
    main()
