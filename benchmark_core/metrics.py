"""Reproducible, strictly size-matched RGB image metrics; independent of Studio."""
from pathlib import Path
import math
import statistics
import csv
import json
import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

def read_rgb(path):
    with Image.open(path) as image:
        # Never silently composite transparency or reorient pixels.
        if "A" in image.getbands() or "transparency" in image.info:
            raise ValueError(f"Alpha channel/transparency requires explicit compositing: {path.name}")
        if image.mode not in ("RGB", "L"):
            raise ValueError(f"Convert input explicitly to 8-bit RGB: {path.name} ({image.mode})")
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0

def gaussian_blur(image):
    """Valid separable 11x11 Gaussian window (sigma=1.5)."""
    x = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-(x*x) / (2 * 1.5**2))
    kernel /= kernel.sum()
    h, w, _ = image.shape
    horizontal = sum(k * image[:, i:i+w-10, :] for i, k in enumerate(kernel))
    return sum(k * horizontal[i:i+h-10, :, :] for i, k in enumerate(kernel))

def score(reference, render):
    if reference.shape != render.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("Images must have identical RGB dimensions")
    if min(reference.shape[:2]) < 11:
        raise ValueError("SSIM requires images at least 11 x 11 pixels")
    a, b = reference, render
    mse = float(np.mean((a - b)**2))
    psnr = None if mse == 0 else -10 * math.log10(mse)
    ma, mb = gaussian_blur(a), gaussian_blur(b)
    va = np.maximum(gaussian_blur(a*a) - ma*ma, 0)
    vb = np.maximum(gaussian_blur(b*b) - mb*mb, 0)
    cov = gaussian_blur(a*b) - ma*mb
    c1, c2 = .01**2, .03**2
    ssim = ((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))
    return {"mse": mse, "psnr_db": psnr, "psnr_infinite": mse == 0,
            "ssim": float(ssim.mean())}

def index_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Not a directory: {folder}")
    items = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            key = p.relative_to(folder).with_suffix("").as_posix()
            if key in items:
                raise ValueError(f"Duplicate relative image stem: {key}")
            items[key] = p
    if not items:
        raise ValueError(f"No supported images: {folder}")
    return items

def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def evaluate(reference, renders, output, split="unspecified", perceptual=False):
    """Only score exact relative stems; log every omitted or invalid image."""
    ref, ren = index_images(reference), index_images(renders)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    missing = sorted(ref.keys() - ren.keys())
    extra = sorted(ren.keys() - ref.keys())
    errors, rows = [], []
    lpips_fn = None
    if perceptual:
        import torch
        import lpips
        model = lpips.LPIPS(net="alex").eval().cpu()
        def lpips_fn(a, b):
            def tensor(x):
                return torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None] * 2 - 1
            with torch.no_grad():
                return float(model(tensor(a), tensor(b)).item())
    previews = []
    for key in sorted(ref.keys() & ren.keys()):
        try:
            a, b = read_rgb(ref[key]), read_rgb(ren[key])
            result = score(a, b)
            if lpips_fn:
                result["lpips_alex"] = lpips_fn(a,b)
            row = {"image": key, "width": a.shape[1], "height": a.shape[0], **result}
            rows.append(row)
            if len(previews) < 12:
                names = []
                for image, label in ((a,"original"),(b,"render")):
                    fn = f"pair-{len(previews)+1:02d}-{label}.jpg"
                    pic = Image.fromarray(np.rint(image*255).astype(np.uint8))
                    pic.thumbnail((640, 480), Image.Resampling.LANCZOS)
                    pic.save(out / fn, quality=90)
                    names.append(fn)
                previews.append({"image": key, "original": names[0], "render": names[1]})
        except (ValueError, OSError, RuntimeError) as exc:
            errors.append({"image": key, "error": str(exc)})
    finite = [r["psnr_db"] for r in rows if r["psnr_db"] is not None]
    summary = {"split": split, "paired_count": len(rows), "reference_count": len(ref),
               "render_count": len(ren), "missing_renders": missing, "extra_renders": extra,
               "errors": errors, "perfect_pairs": sum(r["psnr_infinite"] for r in rows),
               "median_finite_psnr_db": statistics.median(finite) if finite else None,
               "mean_finite_psnr_db": statistics.mean(finite) if finite else None,
               "mean_ssim": statistics.mean(r["ssim"] for r in rows) if rows else None,
               "mean_lpips_alex": statistics.mean(r["lpips_alex"] for r in rows)
                 if perceptual and rows else None, "lpips_requested": perceptual,
               "method": "8-bit RGB; no resize, registration, masks or color-management; 11x11 Gaussian SSIM, sigma 1.5, valid window, RGB mean; PSNR finite-only summary; perfect pairs separately",
               "preview_pairs": previews}
    write_csv(out / "images.csv", rows, ["image","width","height","mse","psnr_db",
              "psnr_infinite","ssim","lpips_alex"])
    write_json(out / "quality.json", summary)
    return summary
