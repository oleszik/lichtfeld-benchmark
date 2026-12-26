"""Thread-safe recorder. Native hooks only submit small scalar samples.

NVIDIA process is invoked by a background worker; no subprocess runs on the
training thread. Missing GPU samples remain missing.
"""
from datetime import datetime, timezone
from pathlib import Path
import csv
import subprocess
import threading
import time
from .reporting import new_run, write_training, number, gpu_summary

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def nvidia_sample(seconds):
    cmd = ["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.total",
           "--format=csv,noheader,nounits"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=5,
            check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    rows = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 4: continue
        uuid,name,used,total = (v.strip() for v in row)
        u,t = number(used),number(total)
        if u is None or t is None or t <= 0 or u < 0: continue
        rows.append({"seconds": seconds, "gpu_uuid": uuid, "gpu_name": name,
                     "used_mib": u, "total_mib": t})
    return rows

def step_from(hook, seconds):
    return {"seconds": seconds, "iteration": int(hook.get("iteration", 0)),
            "loss": number(hook.get("loss")),
            "gaussians": hook.get("num_splats", hook.get("num_gaussians")),
            "planned_iterations": hook.get("iterations"), "paused": bool(hook.get("is_paused"))}

class Recorder:
    def __init__(self, root, period=1.0, iterations_per_sample=100, sampler=nvidia_sample):
        self.root = Path(root)
        self.period=period
        self.every=iterations_per_sample
        self.sampler=sampler
        self.lock=threading.RLock()
        self.stop_event=threading.Event()
        self.run=None
        self.last_path=None
        self.status="Ready — waiting for training to start"
        self.pending=[]
        self.worker=threading.Thread(target=self._worker, name="lichtfeld-benchmark-gpu", daemon=True)
        self.worker.start()

    def _time(self, run): return time.monotonic()-run["clock"]

    def set_root(self, root):
        with self.lock:
            self.root=Path(root).expanduser()

    def start(self, hook):
        with self.lock:
            if self.run:
                self._finish_locked("interrupted_by_new_start")
            first=step_from(hook,0)
            self.run={"clock":time.monotonic(),"path":new_run(self.root,"training"),
                      "started_utc":utc_now(),"steps":[first],"gpu":[],
                      "gpu_errors":set(),"start_iteration":first["iteration"]}
            self.status="Recording training and GPU memory"

    def step(self, hook):
        with self.lock:
            run=self.run
            if run is None: return
            iteration=int(hook.get("iteration",0))
            if iteration-run["steps"][-1]["iteration"] >= self.every:
                run["steps"].append(step_from(hook,self._time(run)))

    def finish(self, hook):
        with self.lock:
            if self.run is not None:
                self.run["steps"].append(step_from(hook,self._time(self.run)))
                outcome=hook.get("terminal_state") or "unknown"
                self._finish_locked(outcome if outcome in ("completed","stopped","failed") else "unknown")

    def _finish_locked(self, outcome):
        r=self.run
        self.run=None
        final=r["steps"][-1]
        seconds=self._time(r)
        meta={"kind":"recorded_training","started_utc":r["started_utc"],"ended_utc":utc_now(),
              "terminal_state":outcome,"start_iteration":r["start_iteration"],
              "final_iteration":final["iteration"],"planned_iterations":final["planned_iterations"],
              "final_loss":final["loss"],"final_gaussians":final["gaussians"],
              "observed_wall_seconds":seconds,
              "mean_iterations_per_wall_second":(final["iteration"]-r["start_iteration"])/seconds if seconds>0 else None,
              "gpu_sample_period_seconds":self.period,"training_sample_iterations":self.every,
              "gpu_sampling_errors":sorted(r["gpu_errors"]),
              "notes":"Wall time includes pauses; coverage begins at the recorded start hook. No historical peak is inferred."}
        self.pending.append((r["path"],meta,r["steps"],r["gpu"]))
        self.status="Saving report"

    def _worker(self):
        while True:
            with self.lock:
                pending=self.pending[:]
                self.pending.clear()
                run=self.run
                end=self.stop_event.is_set()
            for path, meta, steps, gpu in pending:
                try:
                    write_training(path,meta,steps,gpu)
                    with self.lock:
                        self.last_path=path
                        self.status=f"Saved: {path}" if self.run is None else "Recording new training"
                except Exception as exc:
                    with self.lock:
                        self.status=f"Report error: {exc}"
            if end: break
            if run is not None:
                try:
                    rows=self.sampler(self._time(run))
                    with self.lock:
                        if self.run is run: run["gpu"].extend(rows)
                except (OSError,ValueError,subprocess.SubprocessError) as exc:
                    with self.lock:
                        if self.run is run: run["gpu_errors"].add(type(exc).__name__)
            self.stop_event.wait(self.period)

    def state(self):
        with self.lock:
            r=self.run
            return {"status":self.status,"path":str(self.last_path) if self.last_path else None,
                    "recording":r is not None,
                    "samples":len(r["steps"]) if r else 0,
                    "gpu":gpu_summary(r["gpu"]) if r else []}

    def close(self):
        with self.lock:
            if self.run: self._finish_locked("plugin_unloaded")
            self.stop_event.set()
        self.worker.join(timeout=8)
