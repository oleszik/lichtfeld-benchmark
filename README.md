# LichtFeld Benchmark

A standalone, local-first evaluation plugin for **LichtFeld Studio**. Measure training speed, sampled GPU memory, loss and Gaussian counts; compare aligned renders with source images; and retain portable reports for repeatable experiments.

This is an independent community project, not an official LichtFeld Studio component. It does not depend on any drone-mapping project.

**Status:** v0.1.1 development preview. The plugin targets the documented LichtFeld Studio v0.5.5 / plugin API v1 contract; its Python core is tested independently. The native in-app integration still needs a Windows/Linux Studio smoke test.

## Install in LichtFeld Studio

After the repository is accessible to you, open Studio's Python console:

```python
import lichtfeld as lf
lf.plugins.install("oleszik/lichtfeld-benchmark")
# If it is installed but not loaded:
# lf.plugins.load("lichtfeld_benchmark")
```

If GitHub installation is unavailable (for example a private repository), clone or download this repository, then copy its contents into a single folder named `lichtfeld_benchmark` inside `~/.lichtfeld/plugins/`. Do not add a second nested repository folder. On Windows this is normally `%USERPROFILE%\.lichtfeld\plugins\lichtfeld_benchmark`. Open the plugin manager, refresh and load the Benchmark plugin. Plugin-local dependencies are NumPy and Pillow. Use the plugin manager to install them rather than modifying Studio's embedded Python manually. LPIPS/PyTorch are deliberately not listed in the plugin manifest, so the plugin installer does not need to resolve large optional ML dependencies; the optional LPIPS CLI installation is described below.

Already installed v0.1.0? Save any active project, finish training, and run `lf.plugins.update("lichtfeld_benchmark")` to install v0.1.1, which fixes the panel drawing after Apply output folder.

The plugin registers a **Benchmark** tab in the main panel. If it does not appear, use the console to inspect `lf.plugins` and the plugin's log. The host SDK details are documented in the [v0.5.5 development guide](https://github.com/MrNeRF/LichtFeld-Studio/blob/v0.5.5/docs/plugins/getting-started.md) and [API reference](https://github.com/MrNeRF/LichtFeld-Studio/blob/v0.5.5/docs/plugins/api-reference.md).

## 1. Capture the next training

1. Load the plugin before starting training.
2. Enter a report folder and click **Apply output folder**. The default is `~/LichtFeldBenchmarks/`.
3. Train normally. The recorder samples loss and Gaussian count every 100 iterations and attempts to sample NVIDIA device memory once per second.
4. The training-end hook writes a unique run folder, marking whether the host reported completed, stopped, failed or unknown. The unload path marks an unfinished run as plugin_unloaded, not completed.
5. Open that folder's `report.html` in a browser. Reports need no web server.

The plugin does not change trainer options, restart training, alter the scene, delete Gaussians or upload your images. GPU sampling uses `nvidia-smi` on PATH. It measures **whole GPU memory**, including Studio, the operating system and other applications; it is not LichtFeld-specific CUDA allocator memory. A one-second sampled peak is a lower bound on the true peak. Missing samples are not substituted with zero. No NVIDIA driver or GPU is necessary to use the image scorer.

Wall-clock duration includes pauses and any observed resumed portion of training. The plugin needs to be loaded when training starts to record the full run; it does not attach retroactively to a run already in progress.

## 2. Existing or finished training

Click **Save current trainer snapshot** while the trainer is loaded. It saves the current/final iteration, loss, Gaussian limit and actual count, strategy, reported elapsed time, dataset settings and native loss/PSNR buffers (if available). Buffer indices are not assumed to be training iterations. Native PSNR is only meaningful with the host's actual evaluation configuration; if evaluation was disabled the buffer may be empty.

For an already completed run there is no way for this plugin to recover a missing historical VRAM log. It reports no GPU history instead of inventing one.

## 3. Reconstruction image quality

For more useful numerical metrics, prepare a directory of original images and a directory of renders at the **same calibrated camera poses**, with matching intrinsics, exposure/color pipeline and resolution. A source `room/001.jpg` matches `room/001.png` in the render folder, by exact relative path stem. Files with duplicate stems are rejected. Unmatched and invalid pairs are reported.

In the Benchmark tab, enter both folders and explicitly mark the split (held-out, training or unspecified), then click **Evaluate matched images**. No scene renderer is invoked for this operation. The current version expects you to supply the correctly matched renders; a random free-view screenshot is not an appropriate reference-frame render.

LichtFeld v0.5.5 also has native training evaluation options. If evaluation is enabled before training, keep its outputs and settings; use the corresponding calibrated reference/render pairs for the plugin. Do not mix training-view scores and held-out scores. Native masked/HDR metrics can differ from this plugin's independent 8-bit RGB metrics.

The report includes:

- Per-image MSE and PSNR (dB). Perfect matches are flagged as infinite PSNR, not assigned an arbitrary value. Finite-only mean and median are labelled separately.
- RGB SSIM using an 11×11 Gaussian window (sigma 1.5, valid border, K1=0.01, K2=0.03), averaged across pixels and channels.
- LPIPS (AlexNet, optional standalone CPU mode).
- Up to 12 paired image previews and a full per-image CSV.
- Coverage, unmatched images, invalid dimensions, and evaluation split.

No automatic scaling, crop, registration, masks, alpha compositing, HDR conversion or ICC profile conversion is performed. Prepare equivalent 8-bit RGB inputs yourself. PSNR and SSIM describe image reconstruction fidelity, **not absolute 3D geometry accuracy**.

## 4. Free-view evidence

Navigate to a novel viewpoint and click **Export current viewport image**. Take several views to document floaters, holes, stretched splats and geometry errors. Each export is stored in its own report folder and never replaces an existing image. Native export may be unavailable in certain scene states; the panel reports the error.

## 5. Use it without LichtFeld

The CLI provides the same metric and report generation code without importing the native runtime.

```bash
python -m pip install -r requirements.txt
python cli.py quality --reference path/to/original --renders path/to/render --split held_out
python cli.py compare path/to/run-a path/to/run-b --output comparison.csv
```

Optional LPIPS requires PyTorch, torchvision and the lpips package in a suitable standalone Python environment. Install those separately (use the official PyTorch installation instructions for your platform). With `--lpips`, LPIPS may download pretrained model weights on first use; it runs on CPU and can take time on large images.

```bash
python -m pip install torch torchvision lpips
python cli.py quality --reference originals --renders renders --split held_out --lpips
```

The comparison CSV does not rank runs or claim they share a dataset. Compare only identical sources, split, resolution and methodology. Training and quality runs are independent: associate the relevant quality run with its training run in your own experiment notes.

## Report files

| File | Meaning |
|---|---|
| report.html | Local readable report with loss, splat growth, GPU charts or image comparisons |
| training.json / training.csv | Training summary and sampled per-iteration telemetry |
| gpu.csv | Timestamp-relative memory samples, per GPU UUID |
| loss_buffer.csv / native_psnr_buffer.csv | Optional historical buffers from a trainer snapshot |
| quality.json / images.csv | Summary and individual image quality scores |
| pair-*.jpg | Small original/render comparison previews |

Each run is uniquely named and saves outside the active project. No data are automatically posted to GitHub. Avoid sharing reports containing images or paths you want to keep private.

## Development

```bash
python -m unittest discover -s tests -v
python -m compileall -q .
```

A native acceptance test is still required: load in a fresh v0.5.5 instance, confirm the panel displays, perform a short training, verify hook output, inspect sampled GPU memory, capture the finished trainer and export a viewport. Verify plugin unload/reload and confirm no scene/settings changes. Compare against a separately observed NVIDIA memory log; sampling schedules can produce slightly different peaks.

### Roadmap

- Native smoke test and compatibility matrix (Windows/Linux).
- Integrate Studio's calibration-aware evaluation output into each report automatically.
- Match training and quality reports with a shared experiment ID and dataset fingerprint.
- Process-specific VRAM through NVML where drivers support it; compare runs in the UI.
- Camera-pose-aligned rendering using an exact-intrinsics host API, when supported, rather than approximating poses/FOV.
- Geometry sanity checks with independent depth/point-cloud references.
- Plugin marketplace submission, after compatibility testing.

## License

MIT. This repository does not include Studio source code or user datasets.
