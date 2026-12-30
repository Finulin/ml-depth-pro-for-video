# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This is a fork of Apple's Depth Pro that adds a full **video → depth → stereo/3D** pipeline on top of the original monocular depth model. Most active development is in the shell orchestrators, the `src/depth_pro/cli/` tools, and their tkinter GUIs — the `network/` model code is largely upstream. Note: CLI help text, comments, and GUI labels are written in **German**; match that when editing them.

## Setup

```bash
# The conda env used by all shell scripts is named "depth-pro-for-video"
conda create -n depth-pro-for-video python=3.12
conda activate depth-pro-for-video
pip install torch torchvision
pip install -e .
# optional: LaMa inpainting + linter (0.1.2 of simple-lama would downgrade Pillow to 9.5)
pip install "simple-lama-inpainting==0.1.0" "pillow>=11" "pillow_heif>=1.1" ruff

# Download pre-trained model weights (~1.9 GB) into checkpoints/
source get_pretrained_models.sh
```

The shell scripts (`video2depth.sh`, `depth2stereo.sh`, `floating_window.sh`) run `conda activate depth-pro-for-video` themselves, so the env name matters. ML stereo methods additionally clone [nunif](https://github.com/nagadomi/nunif) into `~/.cache/nunif_repo` on first use (~400 MB, automatic).

**Python version:** the env must be **Python ≥ 3.12**. nunif master would still import on 3.9, but the nunif **dev** branch evaluates PEP-604 unions at runtime and uses `typing.Self` — on 3.9 `import nunif` fails with a `TypeError`, so `--nunif-ref dev` and the `monobw*` methods break (`_exit_nunif_load_error()` says so). Since 2026-10-17 `depth-pro-for-video` is Python 3.12.15 / torch 2.14.1 (MPS); the previous 3.9.25 / torch 2.8 env is kept as `depth-pro-for-video-py39`. Verified in the new env on the example clip: `depth-pro-run` on an image, `depth2stereo` with row_flow, mlbw_inpaint, forward_inpaint and `monobw_inpaint --nunif-ref dev`, the last also through `depth2stereo.sh`.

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

# 5. REAL stereo footage: transparent overlay video containing only the bars
#    (needs a depth map from the stereo-depth project incl. its _disp.json sidecar)
fw-overlay -l <clip_L.mp4> --format lr --convergence-px 12
python fw_overlay_gui.py     # same thing with a live preview for picking d0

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

- **Classic** (`none`, `geometric`, `lama`): forward-warp then directional/morphological fill or LaMa. `_load_lama()` loads the TorchScript weights itself instead of via `SimpleLama()`: the package calls `torch.jit.load` without `map_location`, which fails without CUDA because the weights were saved as CUDA tensors. LaMa runs on MPS (~0.8 s per eye at 1280×536, vs. ~3.5 s on CPU, same output); `fill_holes_lama()` also crops the package's pad-to-8.
- **nunif/iw3 ML backward-warp** (`row_flow`, `row_flow_v3_sym`, `mlbw_l2`, `mlbw_l2s`, `mlbw_l4`, `mlbw_l4s`): hole-free; the method name is passed straight to iw3's `create_stereo_model()`, which also picks the MLBW divergence level (d1/d2/d3) from `--divergence`. MLBW is trained up to divergence 10.0, row_flow up to 5.0; the `*s` variants are the small/low-memory models.
- **`monobw`** (nunif dev only): heuristic backward warp **without weights** (`sbs.monobw`: monotone mapping via `cummax` + `torch.searchsorted`, which runs on MPS), similar to row_flow_v3 but faster. Applied via `iw3.backward_warp.apply_divergence_monobw`.
- **nunif/iw3 ML inpaint** (`forward_inpaint`, `mlbw_inpaint`, `monobw_inpaint`): temporal `ForwardInpaintVideo` / `MLBWInpaintVideo` / `MonoBWInpaintVideo` (dev only) (12-frame queue, `flush()` at the end). `--inpaint-model NAME` selects alternative weights from iw3's `inpaint_models.yml` (default `light_inpaint_v1`), so new upstream inpaint releases need no code change. `--inpaint-overlap-frames PRE [POST]` sets the classes' `pre_padding`/`post_padding` (context frames per 12-frame block; default 3/3, PRE + POST ≤ 11) — the constructor args exist on master and dev alike.

`_NUNIF_DEV_METHODS` lists the dev-only methods; `_require_nunif_method()` imports their module right after argument parsing and exits with "use `--nunif-ref dev`" if the selected nunif lacks it — before any video is decoded.

All ML models are loaded from the nunif checkout via `_ensure_nunif()` (adds it to `sys.path`, imports `nunif` + `iw3`) and cached in `_nunif_model_cache` keyed by `(method, device, inpaint_model, overlap_frames)`. Which checkout is chosen by `_select_nunif_ref()`, which `main()` calls **before any iw3 import**:

- default: the clone in `~/.cache/nunif_repo` (stays on master; cloned on first use).
- `--nunif-ref REF` (branch, tag or commit, e.g. `dev`): a separate **git worktree** `~/.cache/nunif_repo@REF` (detached HEAD at the fetched commit), used only for that run. The clone and runs without the flag are untouched — the user explicitly chose this over switching the clone. The GUI has a "nunif-Ref" field and sends `--nunif-ref dev` automatically for `monobw*`.

Nothing is auto-updated — `--update-nunif` runs `git pull --ff-only` in the clone, or re-fetches REF and checks the worktree out at the new commit; the revision (plus REF) is printed on every ML run. Weights live inside each checkout (`iw3/pretrained_models/hub`, ~30 MB), so a new worktree downloads them once.

The iw3 API differs between master and dev (the dev `base_inpaint.py` refactoring): on dev every video-inpaint `flush()` takes `inner_dilation`/`outer_dilation`/`enable_amp` and silently uses 0 if they are omitted, while master's `ForwardInpaintVideo.flush()` takes nothing. The temporal loop therefore calls `infer()`/`flush()` through `_call_supported()`, which drops keyword args a signature doesn't know. `create_stereo_model`, `apply_divergence_nn_LR`, `ConvergenceEstimator` and `INPAINT_MODELS` are compatible on both — verified on the example clip on MPS for row_flow, row_flow_v3_sym, mlbw_l2, mlbw_l2s, all three `*_inpaint` methods, monobw, sod_v1 + floating window, overlap frames and `--max-width`.

Two MPS workarounds patch iw3 at load time (on MPS only):

- `_monobw_warp_mps` replaces `MonoBW.warp`: it samples with `grid_sample(padding_mode="border")`, which MPS rejects ("Unsupported Border padding mode"; iw3's own `backward_warp()` already falls back to reflection, MonoBW doesn't). With `align_corners=True`, a grid clamped to [-1, 1] plus reflection is exactly border.
- `_ordered_index_copy_mps` replaces `iw3.forward_warp.ordered_index_copy` for `forward_inpaint`. On master it uses deterministic `index_copy_`, which **hangs the GPU after 1–3 frames** on MPS (a long-standing bug: forward_inpaint never finished on this Mac). On dev (commit 563feb51) it uses `scatter_reduce_(amax)` on int64, which MPS rejects ("not supported for torch.int64"). The replacement is the dev algorithm with int32 positions — bit-identical to dev's version on CPU and MPS.

`--max-width` downscales for ML inference to save memory, and applies to both ML families. `monobw` is the exception: it computes its warp grid at depth resolution and interpolates it up to the RGB, so only the **depth** is shrunk (`_shrink_to_width`) and the eyes stay at full resolution. The inpaint models do it internally (they downscale RGB only and take the original width as `base_width`); the warp models need `_limit_width()` to downscale **RGB and depth together**, because `iw3.backward_warp.apply_divergence_nn_delta` derives the warp grid and `delta_scale` from the *depth* tensor's shape and applies them to the RGB. Either way the eyes come back at reduced size and `_write_pair()` scales them back up — which is also why `_write_pair()` scales `pad_h`/`pad_w` by the received width before cropping the reflect padding (those values are computed at full resolution in `_preprocess()`).

Key controls: `--format` (half-sbs/full-sbs/top-bottom/anaglyph/lr), `--divergence` (parallax %), `--convergence` (zero-parallax plane), `--convergence-mode` (`constant` vs `sod_v1` — iw3's salient-object-detection model picks the plane per frame from the main subject, smoothed by `--convergence-ema-decay`; with `sod_v1` the `--convergence` value means position *within* the subject), `--synthetic-view` (both/left/right), `--norm-mode` (`global` percentile-clipped scale over the whole clip vs `none`), `--depth-near` (which tone = near; `white` matches video2depth output), edge/inner/outer `--*-dilation`, `--reflect-pad`.

The per-frame convergence is computed in `_preprocess()` before edge dilation and reflect padding, and is threaded through all three processing paths (temporal inpaint loop, `apply_nunif_stereo`, classic `forward_warp_rgb`).

**Depth convention**: depth videos are stored inverted as `(1 - depth_norm) * 65535` (white = near); `load_depth_source()` inverts this back. `.npz` holds raw meters.

### Stage 3 — Floating window (`src/depth_pro/cli/floating_window.py`)

Adds black side bars to L/R or anaglyph stereo to fix window-violation discomfort; `--smoothing` controls bar-width temporal smoothing.

Bar width comes from `compute_fw_edge_widths(depth, divergence, convergence, W)`, which measures the inter-ocular disparity `(depth - convergence) * divergence * 0.01 * W` in an edge band — the same quantity the warp produces, for every `--synthetic-view` setting.

The band/percentile/cap part of that lives in `edge_violations_px()` (uncapped p95 per edge) and `edge_widths_from_shift()` (same, clamped to `[_DFW_MIN_PX, W * max_frac]`). Both take a ready-made shift map, so the *source* of the parallax is pluggable: `compute_fw_edge_widths()` synthesizes it, `fw_overlay.py` measures it.

`max_frac` defaults to `_DFW_MAX_FRAC` (7 % of the width — 134 px at 1920). The cap exists because bar width follows the *measured* edge parallax, and a broken or extremely near depth value at the edge would otherwise pull half the frame black for a frame or two. It is a taste threshold, not physics.

`max_frac_from_pct()` (in `floating_window.py`, next to the constant it validates against) converts the CLI percent to that fraction and enforces `_DFW_MAX_FRAC_MIN`…`_DFW_MAX_FRAC_MAX` = 0.5…100 %; **100 % means the bar may be as wide as the frame, i.e. no effective cap**. `describe_max_bar()` renders it for logs and GUIs (`7 % = 134 px` / `aus`).

Exposed as `--max-bar-pct` by `depth2stereo` (forwarded through `depth2stereo.sh`'s two-value arg whitelist) and by `fw-overlay`; both GUIs offer a spinbox plus a "Deckelung ganz abschalten" checkbox that sends 100. The standalone `floating-window` tool still uses the fixed default.

**This stage assumes a single fixed convergence plane.** Stage 2's `--floating-window` computes the bars from the *per-frame* plane and therefore also works with `--convergence-mode sod_v1`; this standalone tool cannot know that plane and would place bars against the wrong reference (measured on the example clip: 9–12 px bars where zero were needed). For sod_v1 clips use `depth2stereo --floating-window` instead — it is the better path anyway, since it applies the bars to the L/R eyes before the output format is built and needs no extra re-encode.

### Stage 3b — Floating-window overlay for *real* stereo (`src/depth_pro/cli/fw_overlay.py`)

`fw-overlay` covers a different domain from everything above: footage that was **shot** in stereo, whose parallax is already in the image. Its depth maps come from the sibling project `/Volumes/ZIKE/Projekte/GitHub/stereo-depth` (RAFT-Stereo / IGEV), not from Depth Pro.

Because the disparity there is a real measurement in pixels, the bar width is measured rather than modelled — there is no `--divergence`. `stereo-depth --norm-mode fixed` (its default) freezes the percentile scale and writes `<depth>_disp.json`; `DispScale` turns a depth frame back into pixel disparity via `disp_px = lo + value * (hi - lo)`, rescaled by `W / eye_width` when the geometries differ. Without that sidecar the tool refuses to run — guessing the scale is exactly the failure mode it exists to remove.

Consequences that follow from measured units:

- `--max-bar-pct` raises or lowers the bar-width ceiling (default 7 % of the width, 100 = off); `fw_overlay_gui.py` offers it as a spinbox that also drives the live preview.
- `--convergence-px` is the zero-parallax plane as a **disparity offset in pixels** (default 0 = footage already converged), matching the horizontal image translation you set in the NLE. Anything with `disp_px > d0` sits in front of the screen.
- Output is a **ProRes 4444 `.mov` with alpha**: black bars, everything else fully transparent, as an overlay track. `--format lr | half-sbs | full-sbs | top-bottom` must match the stereo video you lay it over; `half-sbs` halves the bar widths, since the eyes are squeezed to W/2 there.
- The render loop decodes **no RGB at all** — the bars are plain rectangles drawn into a zeroed BGRA buffer, and the L/R videos only supply geometry and fps.

`FwWidthTracker` bundles scale, `--convergence-px` and the snap-in/fade-out smoothing so the GUI preview runs the identical computation as the render pass.

Three tools, three domains — do not mix them up:

| Tool | Stereo | Convergence plane | Bars |
|---|---|---|---|
| `depth2stereo --floating-window` | synthetic | per frame (`sod_v1`) or fixed | burnt into the eyes |
| `floating-window` | synthetic | fixed, normalized 0–1 | burnt into the eyes |
| `fw-overlay` | **real** | fixed, **in pixels** | separate transparent track |

### Shared video I/O (`src/depth_pro/cli/videoio.py`)

Stages 2 and 3 read RGB and depth **frame by frame**, never as a whole clip — a 7000-frame 1920×820 sequence would be >40 GB as float32 depth plus ~33 GB of RGB, which got the process OOM-killed (exit code 137). `rgb_frame_stream()` and `DepthSource.frames()` are generators over the ffmpeg pipe; `DepthSource` also streams `.npz` (including `savez_compressed`) member-wise via `zipfile`, so peak RSS stays under 1 GB regardless of clip length. `DepthSource.frames()` may be called repeatedly for a fresh pass — `depth2stereo --norm-mode global` uses one to sample percentiles (200 frames × 20 000 px) before the real run.

This module is a leaf on purpose: `depth2stereo.py` and `fw_overlay.py` import from `floating_window.py`, so shared readers must not live in either of them.

`rgb_frame_stream()` and `DepthSource.frames()` also take `start_frame`/`count` for single-frame access (`ffmpeg -ss` before `-i`, i.e. fast but not frame-exact in every container). That path exists for the `fw_overlay_gui.py` preview only — the render loops always stream from the beginning.

### GUIs

`depth2stereo_gui.py`, `floating_window_gui.py` and `fw_overlay_gui.py` (repo root) are tkinter front-ends that build a command line and run it via `subprocess`, streaming output. `depth2stereo_gui.py` goes through the `.sh` script; the other two call the console entry point directly (`_find_binary()`).

All three remember their parameters (never the input/output paths) in `~/.config/depth-pro-for-video/<gui>.json`: saved on close, Cmd+Q, Ctrl+C and Run, loaded at startup. The shared code is `gui_settings.py` (repo root). A new parameter must be added to that GUI's `SETTINGS` dict (attribute name → allowed values) to be remembered; values that fail that check fall back to the default. `bind_quit()` exists because Tk on macOS bypasses `WM_DELETE_WINDOW` for Cmd+Q and Ctrl+C; the SIGINT handler must be installed after `Tk()`. When testing a GUI, point `SETTINGS_FILE` (or `HOME`) elsewhere — otherwise the user's real settings are loaded and overwritten.

`fw_overlay_gui.py` additionally *computes*: it imports `DispScale` / `FwWidthTracker` from `src/` for a live preview (frame slider, debounced, worker thread, `ffmpeg -ss` seek). The smoother is primed with `3 × smoothing` depth frames before the target frame, otherwise the preview would show the unsmoothed jump.

That import block is guarded, and on failure `_reexec_in_env()` re-runs the script under the interpreter sitting next to the located `fw-overlay` binary (`os.execv`, guarded against loops by the `FW_OVERLAY_GUI_REEXEC` env var). Plain `python fw_overlay_gui.py` otherwise picks up the Anaconda *base* env, which has no cv2, and the preview would silently disable itself even though everything is installed. If no env interpreter can be found, the GUI still builds and runs commands and the preview label names the interpreter plus the command to use instead.

A layout trap worth remembering: in Tk, `width`/`height` on a `Label` without an image count in **characters and lines**, not pixels. The preview placeholder must therefore be a `Canvas` (whose options are pixels) — as a Label it requested ~5766 × 3206 px and squeezed the window into an unusable sliver.

Console entry points (`pyproject.toml`): `depth-pro-run`, `depth2stereo`, `floating-window`, `fw-overlay`.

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
