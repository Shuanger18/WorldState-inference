# WorldState demo inputs

Each scene has three files with the same stem. The PNG supplies the first frame, the TXT file contains the full English prompt, and the NPZ stores the per-frame camera-to-world transforms (`c2w`) and intrinsics (`intrinsics`). Each intrinsics row contains `fx, fy, cx, cy` in pixels.

The six scene IDs are `white_house`, `living_room`, `dining_room`, `pool_villa`, `glacial_lake`, and `waterfall`. See the [demo table](../README.md#1-choose-a-demo) for commands, frame counts, and durations.

## Reading the manifest

Read `cases` from [manifest.json](manifest.json). Resolve `image_path`, `context_bundle`, and `prompt_path` relative to this directory. Set `num_frames` to `total_frames`. The Refiner removes the conditioning frame, so each output contains `total_frames - 1` frames at 1280 × 704 and 16 fps.

## Reproduction settings

Use the WorldState checkpoint, the bidirectional VAE, and the Refiner. The demos use `chunk_flow_euler`, 60 steps, CFG 5, flow shift 8, seed 42, and 3 latent frames per block. See [runtime and weights](../README.md#2-set-up-the-runtime-and-weights) for installation instructions.

`worldstate.safetensors` SHA-256 `fe459aca905d3881431aa8bc031d1c01c4e893fa64198c831bed3063aa07ab17`

VAE SHA-256 `107cc359e3c4bce18c53d98686f4b3fe10c4207b6665d89b38b0741270514bfb`
