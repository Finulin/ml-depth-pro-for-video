# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This is a fork of Apple's Depth Pro that adds a full **video → depth → stereo/3D** pipeline on top of the original monocular depth model. Most active development is in the shell orchestrators, the `src/depth_pro/cli/` tools, and their tkinter GUIs — the `network/` model code is largely upstream. Note: CLI help text, comments, and GUI labels are written in **German**; match that when editing them.

## Setup

```bash
# The conda env used by all shell scripts is named "depth-pro-for-video"
conda create -n depth-pro-for-video python=3.12
conda activate depth-pro-for-video
pip install -e .

# Download pre-trained model weights (~1.9 GB) into checkpoints/
source get_pretrained_models.sh
```

The shell scripts (`video2depth.sh`, `depth2stereo.sh`, `floating_window.sh`) run `conda activate depth-pro-for-video` themselves, so the env name matters. ML stereo methods additionally clone [nunif](https://github.com/nagadomi/nunif) into `~/.cache/nunif_repo` on first use (~400 MB, automatic).

## Common Commands

```bash
# 1. Depth estimation on an image / directory of frames
depth-pro-run -i <image_or_dir> -o <output_dir>

# Temporal filtering on video frames (note flags: --filter-mode / --smooth / --window-size)
depth-pro-run -i <frames_dir> -o <output_dir> --filter-mode ema --smooth 0.6
depth-pro-run -i <frames_dir> -o <output_dir> --save-npz   # also emit raw float32 metric depth

# 2. Process a whole video end-to-end (extract → infer → encode depth video)
./video2depth.sh <video.mp4> [filter_mode] [param1] [param2]

# 3. Build a stereo/3D video from an RGB video + its depth (.npz or depth video)
./depth2stereo.sh --format half-sbs --inpainting geometric <video.mp4> [out_prefix]
depth2stereo -i <video.mp4> -d <depth.npz> -o <out_prefix> --format anaglyph

# 4. Apply a floating-window (black side bars) to an L/R or anaglyph stereo video
./floating_window.sh ...     # or:  floating-window -i <video> ...

# Lint (ruff config in pyproject.toml: line-length 100, rules E/F/D/I)
ruff check src
# pytest is configured (testpaths=["tests"]) but no tests/ dir exists yet —
# `pytest` currently collects nothing.
```

`add_depth_suffix.sh <dir>` batch-renames videos to `<name>_depth.<ext>` so `depth2stereo.sh`'s auto-discovery can find them.

## Pipeline Architecture

The repo is three stages, chained by file naming conventions in a shared directory:

```
video.mp4 ──video2depth.sh──▶ video_depth.mp4 (+ video_depth.npz)
                                      │
RGB + depth ──depth2stereo.sh──▶ video_stereo.mp4 (SBS / anaglyph / L+R)
                                      │
        L/R stereo ──floating_window.sh──▶ framed stereo video
```

`depth2stereo.sh` auto-discovers depth next to the video, preferring `<name>_depth.npz` (raw metric float32 from `--save-npz`), then `<name>_depthmap.mp4`, then `<name>_depth.mp4`.

### Stage 1 — Monocular depth inference

```
Input Image → Transform → DepthProEncoder → MultiresConvDecoder → Head → depth (meters)
                                                                 → FOVNetwork → focallength_px
```

- `src/depth_pro/__init__.py` — Public API: `create_model_and_transforms()`, `load_rgb()`
- `src/depth_pro/depth_pro.py` — `DepthPro` nn.Module + `DepthProConfig`; `model.infer(image, f_px)` → `{depth, focallength_px}`
- `src/depth_pro/utils.py` — `load_rgb()` (EXIF rotation, HEIC support), `fpx_from_f35()`
- `src/depth_pro/network/encoder.py` — `DepthProEncoder`: image-pyramid + overlapping-patch ViT + full-image ViT → multi-resolution features
- `src/depth_pro/network/decoder.py` — `MultiresConvDecoder`: fuses features bottom-up via `FeatureFusionBlock2d`
- `src/depth_pro/network/fov.py` — `FOVNetwork`: estimates camera FOV for metric conversion
- `src/depth_pro/network/vit_factory.py` — `create_vit()`; only preset in use is `"dinov2l16_384"`
- `src/depth_pro/cli/run.py` — `depth-pro-run` entry point; processes image dirs, applies temporal filters, writes 16-bit PNG; `--save-npz` also writes raw metric `.npz`. Optional `--tiling` splits large frames into 1536×1536 tiles.
- `video2depth.sh` — validates disk space → ffmpeg frame extract → `depth-pro-run` → H.264 encode (CRF 18) → cleanup.

### Stage 2 — Depth → stereo (`src/depth_pro/cli/depth2stereo.py`, ~34 KB, the core of this fork)

Warps the RGB frame by per-pixel disparity derived from depth to synthesize a second eye, then fills disocclusion holes. Two families of hole-fillers selected by `--inpainting`:

- **Classic** (`none`, `geometric`, `lama`): forward-warp then directional/morphological fill or LaMa.
- **nunif/iw3 ML backward-warp** (`row_flow`, `row_flow_v3_sym`, `mlbw_l2`, `mlbw_l2s`, `mlbw_l4`, `mlbw_l4s`): hole-free; the method name is passed straight to iw3's `create_stereo_model()`, which also picks the MLBW divergence level (d1/d2/d3) from `--divergence`. MLBW is trained up to divergence 10.0, row_flow up to 5.0; the `*s` variants are the small/low-memory models.
- **nunif/iw3 ML inpaint** (`forward_inpaint`, `mlbw_inpaint`): temporal `ForwardInpaintVideo` / `MLBWInpaintVideo` (12-frame queue, `flush()` at the end). `--inpaint-model NAME` selects alternative weights from iw3's `inpaint_models.yml` (default `light_inpaint_v1`), so new upstream inpaint releases need no code change.

All ML models are loaded from the cloned nunif repo via `_ensure_nunif()` (clones to `~/.cache/nunif_repo`, adds it to `sys.path`, imports `nunif` + `iw3`) and cached in `_nunif_model_cache` keyed by `(method, device, inpaint_model)`. The clone is never auto-updated — `--update-nunif` runs `git pull --ff-only`, and the clone's revision is printed on every ML run.

`--max-width` downscales for ML inference to save memory, and applies to both ML families. The inpaint models do it internally (they downscale RGB only and take the original width as `base_width`); the warp models need `_limit_width()` to downscale **RGB and depth together**, because `iw3.backward_warp.apply_divergence_nn_delta` derives the warp grid and `delta_scale` from the *depth* tensor's shape and applies them to the RGB. Either way the eyes come back at reduced size and `_write_pair()` scales them back up — which is also why `_write_pair()` scales `pad_h`/`pad_w` by the received width before cropping the reflect padding (those values are computed at full resolution in `_preprocess()`).

Key controls: `--format` (half-sbs/full-sbs/top-bottom/anaglyph/lr), `--divergence` (parallax %), `--convergence` (zero-parallax plane), `--convergence-mode` (`constant` vs `sod_v1` — iw3's salient-object-detection model picks the plane per frame from the main subject, smoothed by `--convergence-ema-decay`; with `sod_v1` the `--convergence` value means position *within* the subject), `--synthetic-view` (both/left/right), `--norm-mode` (`global` percentile-clipped scale over the whole clip vs `none`), `--depth-near` (which tone = near; `white` matches video2depth output), edge/inner/outer `--*-dilation`, `--reflect-pad`.

The per-frame convergence is computed in `_preprocess()` before edge dilation and reflect padding, and is threaded through all three processing paths (temporal inpaint loop, `apply_nunif_stereo`, classic `forward_warp_rgb`).

**Depth convention**: depth videos are stored inverted as `(1 - depth_norm) * 65535` (white = near); `load_depth_source()` inverts this back. `.npz` holds raw meters.

### Stage 3 — Floating window (`src/depth_pro/cli/floating_window.py`)

Adds black side bars to L/R or anaglyph stereo to fix window-violation discomfort; `--smoothing` controls bar-width temporal smoothing.

Bar width comes from `compute_fw_edge_widths(depth, divergence, convergence, W)`, which measures the inter-ocular disparity `(depth - convergence) * divergence * 0.01 * W` in an edge band — the same quantity the warp produces, for every `--synthetic-view` setting.

**This stage assumes a single fixed convergence plane.** Stage 2's `--floating-window` computes the bars from the *per-frame* plane and therefore also works with `--convergence-mode sod_v1`; this standalone tool cannot know that plane and would place bars against the wrong reference (measured on the example clip: 9–12 px bars where zero were needed). For sod_v1 clips use `depth2stereo --floating-window` instead — it is the better path anyway, since it applies the bars to the L/R eyes before the output format is built and needs no extra re-encode.

### Shared video I/O (`src/depth_pro/cli/videoio.py`)

Stages 2 and 3 read RGB and depth **frame by frame**, never as a whole clip — a 7000-frame 1920×820 sequence would be >40 GB as float32 depth plus ~33 GB of RGB, which got the process OOM-killed (exit code 137). `rgb_frame_stream()` and `DepthSource.frames()` are generators over the ffmpeg pipe; `DepthSource` also streams `.npz` (including `savez_compressed`) member-wise via `zipfile`, so peak RSS stays under 1 GB regardless of clip length. `DepthSource.frames()` may be called repeatedly for a fresh pass — `depth2stereo --norm-mode global` uses one to sample percentiles (200 frames × 20 000 px) before the real run.

This module is a leaf on purpose: `depth2stereo.py` imports `compute_fw_edge_widths` from `floating_window.py`, so shared readers must not live in either of them.

### GUIs

`depth2stereo_gui.py` and `floating_window_gui.py` (repo root) are tkinter front-ends that build a command line and run the corresponding `.sh` script via `subprocess`, streaming output. `floating_window.py` also has its own GUI module at `src/depth_pro/cli/floating_window.py`. Console entry points (`pyproject.toml`): `depth-pro-run`, `depth2stereo`, `floating-window`.

## Temporal Filter Modes (`depth-pro-run --filter-mode`)

| Mode | Parameters | Description |
|------|-----------|-------------|
| `none` | — | Raw per-frame output |
| `ema` | `--smooth` (0.1–1.0) | Exponential moving average (default) |
| `ema_norm` | `--smooth`, `--norm-decay`, `--norm-buffer-size` | EMA with temporally-stabilized normalization |
| `median` | `--window-size` (3–15) | Sliding window median |
| `combined` | both above | Median + EMA |
| `bilateral` | `--bilateral-spatial`, `--bilateral-range` | Edge-preserving bilateral filter |
| `optical_flow` | `--flow-alpha` | Motion-aware depth warping |
| `gmm` | `--gmm-components` (2–5) | Gaussian Mixture Model |
| `savgol` | `--window-size` | Savitzky-Golay polynomial |

## Device & Precision

- Default device: MPS (Apple Silicon) → CUDA → CPU fallback (`get_torch_device()`)
- FP16 / AMP available for faster inference (`--inpaint-fp32` forces FP32 in stereo ML inpaint)
- `--torch-compile` and `--low-memory` flags on `depth-pro-run`

## Output Format

- Depth maps: 16-bit PNG (0–65535), normalized per batch; optional raw float32 metric `.npz` via `--save-npz`.
- Encoded videos: H.264, CRF 18, `yuv420p`, written via piped `ffmpeg` (`open_ffmpeg_writer`).
