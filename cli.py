"""Standalone command-line companion (no LichtFeld runtime needed)."""
import argparse
import json
from pathlib import Path
from benchmark_core.metrics import evaluate, write_csv
from benchmark_core.reporting import build_report, new_run

def compare_runs(folders, output):
    rows=[]
    for folder in folders:
        p=Path(folder)
        t=json.loads((p/"training.json").read_text(encoding="utf-8")) if (p/"training.json").is_file() else {}
        q=json.loads((p/"quality.json").read_text(encoding="utf-8")) if (p/"quality.json").is_file() else {}
        if not t and not q: raise ValueError(f"No training.json or quality.json at {p}")
        gpu=t.get("gpu",[])
        # Separate GPU records rather than silently mixing multi-GPU usage.
        rows.append({"run":str(p),"kind":t.get("kind"),"terminal_state":t.get("terminal_state"),
                     "final_iteration":t.get("final_iteration",t.get("iteration")),
                     "gaussians":t.get("final_gaussians",t.get("gaussians")),
                     "loss":t.get("final_loss",t.get("current_loss")),
                     "wall_seconds":t.get("observed_wall_seconds",t.get("elapsed_seconds")),
                     "sampled_gpu_peaks_mib": "; ".join(f"{r['gpu_uuid']}={r['peak_used_mib']}" for r in gpu),
                     "split":q.get("split"),"paired_count":q.get("paired_count"),
                     "median_finite_psnr_db":q.get("median_finite_psnr_db"),
                     "mean_ssim":q.get("mean_ssim"),"mean_lpips_alex":q.get("mean_lpips_alex")})
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    write_csv(output,rows,list(rows[0]))
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    quality=sub.add_parser("quality",help="Score already matched original/rendered image folders")
    quality.add_argument("--reference",required=True)
    quality.add_argument("--renders",required=True)
    quality.add_argument("--output-root",default=str(Path.home()/"LichtFeldBenchmarks"))
    quality.add_argument("--split",choices=["training","held_out","unspecified"],default="unspecified")
    quality.add_argument("--lpips",action="store_true",help="Optional AlexNet LPIPS on CPU; requires lpips and torch")
    compare=sub.add_parser("compare",help="Summarize earlier run folders into CSV")
    compare.add_argument("runs",nargs="+")
    compare.add_argument("--output",required=True)
    args=parser.parse_args()
    if args.command=="quality":
        out=new_run(args.output_root,"quality")
        result=evaluate(args.reference,args.renders,out,args.split,args.lpips)
        build_report(out)
        print(out/"report.html")
        if result["paired_count"]==0: return 2
    else:
        print(compare_runs(args.runs,args.output))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
