"""Local reports; no internet access or project writes."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import html
import json
import math
import statistics
import uuid
from .metrics import write_csv, write_json

def new_run(root, kind):
    root = Path(root).expanduser()
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + kind + "-" + uuid.uuid4().hex[:8]
    return root / name

def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None

def gpu_summary(samples):
    groups = {}
    for item in samples:
        groups.setdefault(item["gpu_uuid"], []).append(item)
    return [{"gpu_uuid": key, "gpu_name": items[0]["gpu_name"],
             "samples": len(items), "peak_used_mib": max(r["used_mib"] for r in items),
             "mean_used_mib": statistics.mean(r["used_mib"] for r in items),
             "total_mib": items[0]["total_mib"]}
            for key, items in sorted(groups.items())]

def write_training(out, meta, steps, gpu, history=None, psnr=None):
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "training.csv", steps, ["seconds","iteration","loss","gaussians","planned_iterations","paused"])
    write_csv(out / "gpu.csv", gpu, ["seconds","gpu_uuid","gpu_name","used_mib","total_mib"])
    if history is not None:
        write_csv(out / "loss_buffer.csv", [{"buffer_index": i,"loss": v} for i,v in enumerate(history)],
                  ["buffer_index","loss"])
    if psnr is not None:
        write_csv(out / "native_psnr_buffer.csv", [{"buffer_index": i,"psnr_db": v} for i,v in enumerate(psnr)], ["buffer_index","psnr_db"])
    data = {**meta, "sample_count": len(steps), "gpu": gpu_summary(gpu),
            "gpu_scope": "Whole-device memory, sampled via nvidia-smi; not process-specific. Short spikes may be missed."}
    write_json(out / "training.json", data)
    build_report(out)

def _table(data):
    esc = lambda s: html.escape(str(s))
    return "<table>" + "".join(f"<tr><th>{esc(k.replace('_',' '))}</th><td>{esc(v if v is not None else 'Not available')}</td></tr>" for k,v in data.items()) + "</table>"

def _plot(rows, field, title):
    pts = [(number(r["seconds"]),number(r[field])) for r in rows]
    pts = [(x,y) for x,y in pts if x is not None and y is not None]
    if len(pts)<2: return ""
    xmin,xmax = min(x for x,y in pts),max(x for x,y in pts)
    ymin,ymax = min(y for x,y in pts),max(y for x,y in pts)
    pts = pts[::max(1,len(pts)//1200)] + [pts[-1]]
    coords = " ".join(f"{55+685*(x-xmin)/max(xmax-xmin,1e-12):.1f},{170-140*(y-ymin)/max(ymax-ymin,1e-12):.1f}" for x,y in pts)
    return f'<h3>{html.escape(title)}</h3><svg viewBox="0 0 760 205" role="img" aria-label="{html.escape(title)}"><path d="M55 20 V170 H740" stroke="#64748b" fill="none"/><polyline points="{coords}" fill="none" stroke="#0f766e" stroke-width="2"/><text x="5" y="28">{ymax:.4g}</text><text x="5" y="170">{ymin:.4g}</text><text x="55" y="194">{xmin:.0f} s</text><text x="670" y="194">{xmax:.0f} s</text></svg>'

def build_report(folder):
    folder=Path(folder)
    parts=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>LichtFeld Benchmark</title><style>body{font:16px system-ui;color:#15282d;margin:0;background:#f3f6f6}main{max-width:1000px;margin:auto;padding:28px}section{background:white;border:1px solid #d5dfdf;border-radius:12px;padding:20px;margin:18px 0}table{border-collapse:collapse;width:100%;overflow-wrap:anywhere}th,td{text-align:left;padding:9px;border-bottom:1px solid #e1e9e9;vertical-align:top}th{width:37%;font-weight:600}svg{width:100%;max-height:230px;font-size:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}img{width:100%;height:auto}figure{margin:0}figcaption{font-size:13px;color:#49616a}a{color:#0f766e}</style><main><h1>LichtFeld Benchmark</h1><p>Local reconstruction evaluation — metrics are evidence, not proof of geometry accuracy.</p>"]
    tp=folder/"training.json"
    if tp.is_file():
        t=json.loads(tp.read_text(encoding="utf-8")); g=t.pop("gpu",[])
        parts+=["<section><h2>Training</h2>",_table(t),"<p><a href='training.csv'>Training samples</a> · <a href='gpu.csv'>GPU samples</a></p>"]
        if (folder/"loss_buffer.csv").is_file(): parts.append("<p><a href='loss_buffer.csv'>Native loss buffer</a></p>")
        if (folder/"native_psnr_buffer.csv").is_file(): parts.append("<p><a href='native_psnr_buffer.csv'>Native PSNR buffer</a></p>")
        with (folder/"training.csv").open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        parts+= [_plot(rows,"loss","Training loss"), _plot(rows,"gaussians","Gaussian count"), "</section><section><h2>GPU memory (sampled)</h2>"]
        if not g: parts.append("<p>No GPU history recorded.</p>")
        with (folder/"gpu.csv").open(newline="",encoding="utf-8") as f: samples=list(csv.DictReader(f))
        for item in g:
            parts.extend([_table(item),_plot([r for r in samples if r["gpu_uuid"]==item["gpu_uuid"]],"used_mib","Device memory (MiB)")])
        parts.append("</section>")
    qp=folder/"quality.json"
    if qp.is_file():
        q=json.loads(qp.read_text(encoding="utf-8")); previews=q.pop("preview_pairs",[])
        parts+=["<section><h2>Image quality</h2>",_table(q),"<p><a href='images.csv'>Per-image metrics</a></p>"]
        for pair in previews:
            parts.append(f'<h3>{html.escape(pair["image"])}</h3><div class="pair"><figure><img src="{pair["original"]}"><figcaption>Original</figcaption></figure><figure><img src="{pair["render"]}"><figcaption>Rendered</figcaption></figure></div>')
        parts.append("</section>")
    parts.append("</main></html>")
    (folder/"report.html").write_text("".join(parts),encoding="utf-8")
