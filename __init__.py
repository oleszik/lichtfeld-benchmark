"""LichtFeld Benchmark plugin entrypoint; only loaded by Studio."""
import pathlib
import threading
import lichtfeld as lf
from .benchmark_core.telemetry import Recorder, utc_now
from .benchmark_core.reporting import new_run, write_training, number, build_report
from .benchmark_core.metrics import evaluate

_DEFAULT = pathlib.Path.home() / "LichtFeldBenchmarks"
_recorder = None
_hooks = None
_jobs = []
_job_lock = threading.Lock()
_job_status = "No evaluation yet"
_job_busy = False
_job_path = None

def _submit(label, fn):
    global _job_busy, _job_status, _job_path
    with _job_lock:
        if _job_busy: return
        _job_busy=True
        _job_status=label
    def run():
        global _job_busy, _job_status, _job_path
        try:
            path=fn()
            with _job_lock:
                _job_path=str(path)
                _job_status="Saved: "+str(path)
        except Exception as exc:
            with _job_lock:
                _job_status=f"Error: {exc}"
        finally:
            with _job_lock: _job_busy=False
    job=threading.Thread(target=run, daemon=True)
    _jobs[:]=[j for j in _jobs if j.is_alive()]
    _jobs.append(job)
    job.start()

def _snapshot(root):
    # Every native read is performed on the panel/main thread, never the worker.
    if not str(root).strip(): raise ValueError("Enter an output folder.")
    if not lf.has_trainer(): raise RuntimeError("No trainer is loaded")
    state = str(lf.trainer_state())
    meta={"kind":"trainer_snapshot","captured_utc":utc_now(),"trainer_state":state,
          "finish_reason":lf.finish_reason(),"iteration":lf.trainer_current_iteration(),
          "planned_iterations":lf.trainer_total_iterations(),
          "current_loss":number(lf.trainer_current_loss()),"gaussians":lf.trainer_num_splats(),
          "max_gaussians":lf.trainer_max_gaussians(),"strategy":str(lf.trainer_strategy_type()),
          "elapsed_seconds":number(lf.trainer_elapsed_seconds()),
          "notes":"Point-in-time snapshot. No pre-plugin GPU history or iteration-to-buffer mapping is reconstructed."}
    history=[number(x) for x in lf.loss_buffer()]
    psnr=[number(x) for x in lf.psnr_buffer()] if hasattr(lf,"psnr_buffer") else []
    params=lf.optimization_params()
    if params is not None:
        for key in ("enable_eval","eval_all","eval_steps","eval_mask","eval_mask_report","eval_flip"):
            try:
                value=getattr(params,key)
                if isinstance(value,(bool,int,float,str,list)): meta["native_"+key]=value
            except (AttributeError,RuntimeError): pass
    meta["native_psnr_samples"]=len(psnr)
    ds=lf.dataset_params()
    if ds is not None:
        for key in ("test_every","resize_factor","max_width","dataloader_seed","use_16bit_color","centralize_dataset"):
            try:
                value=getattr(ds,key)
                if isinstance(value,(bool,int,float,str)): meta["dataset_"+key]=value
            except (AttributeError,RuntimeError): pass
    scene=lf.get_scene()
    if scene is not None:
        try: meta["active_camera_count"]=len(scene.get_active_cameras())
        except (AttributeError,RuntimeError): pass
    path=new_run(root,"snapshot")
    def write():
        write_training(path,meta,[],[],history,psnr)
        return path
    _submit("Saving trainer snapshot…",write)

class BenchmarkPanel(lf.ui.Panel):
    id="lichtfeld_benchmark.main"
    label="Benchmark"
    space=lf.ui.PanelSpace.MAIN_PANEL_TAB
    order=220

    def __init__(self):
        self.root=str(_DEFAULT)
        self.reference=""
        self.renders=""
        self.split="unspecified"
        self.holdout=False
        self.training_views=False
        self.notice=""

    def draw(self,ui):
        if _recorder is None: return
        ui.heading("Training benchmark")
        ui.text_disabled("Read-only. Reports are written outside the active scene.")
        _,self.root=ui.input_text_with_hint("Output folder","Folder for benchmark reports",self.root)
        if ui.button_styled("Apply output folder","secondary"):
            if self.root.strip():
                _recorder.set_root(self.root)
                self.notice="Output folder applied to future runs."
            else: self.notice="Enter an output folder."
        state=_recorder.state()
        ui.text_wrapped(state["status"])
        if state["recording"]:
            ui.label(f"Training samples: {state['samples']}")
            for gpu in state["gpu"]:
                ui.label(f"{gpu['gpu_name']}: peak {gpu['peak_used_mib']:.0f} / {gpu['total_mib']:.0f} MiB")
        ui.text_disabled("GPU memory is device-wide and sampled, not a process-specific maximum.")
        if ui.button_styled("Save current trainer snapshot","secondary"):
            try: _snapshot(self.root)
            except Exception as exc: self.notice=str(exc)
        ui.separator()
        ui.heading("Reconstruction quality")
        ui.text_disabled("Use matched original and rendered images with the same camera calibration.")
        _,self.reference=ui.input_text_with_hint("Original images","Reference folder",self.reference)
        _,self.renders=ui.input_text_with_hint("Rendered images","Render folder",self.renders)
        changed,self.holdout=ui.checkbox("Held-out views (confirmed by me)",self.holdout)
        if changed and self.holdout: self.training_views=False
        changed,self.training_views=ui.checkbox("Training views (confirmed by me)",self.training_views)
        if changed and self.training_views: self.holdout=False
        self.split="held_out" if self.holdout else ("training" if self.training_views else "unspecified")
        with _job_lock:
            busy,status=_job_busy,_job_status
        if not busy and ui.button_styled("Evaluate matched images","primary"):
            ref,ren,split=self.reference.strip(),self.renders.strip(),self.split
            if not (ref and ren and self.root.strip()):
                self.notice="Enter both input folders and an output folder."
            else:
                path=new_run(self.root,"quality")
                def work():
                    evaluate(ref,ren,path,split)
                    build_report(path)
                    return path
                _submit("Scoring images locally…",work)
        ui.text_wrapped(status)
        ui.text_disabled("PSNR and Gaussian-window SSIM. LPIPS is optional in the standalone CLI.")
        ui.separator()
        ui.heading("Free-view evidence")
        if ui.button_styled("Export current viewport image","secondary"):
            try:
                path=new_run(self.root,"view")
                path.mkdir(parents=True)
                result=lf.export_viewport_image(str(path/"view.png"))
                self.notice=f"Viewport exported to {path}" if (path/"view.png").is_file() else f"Export did not create an image: {result}"
            except Exception as exc: self.notice=f"Export error: {exc}"
        if self.notice: ui.text_wrapped(self.notice)

def on_load():
    global _recorder,_hooks
    _recorder=Recorder(_DEFAULT)
    try:
        _hooks=lf.ControlSession()
        # A telemetry failure must never propagate into the trainer.
        def safe(fn):
            def callback(payload):
                try:
                    fn(payload)
                except Exception as exc:
                    with _recorder.lock:
                        _recorder.status=f"Telemetry error: {exc}"
            return callback
        _hooks.on_training_start(safe(_recorder.start))
        _hooks.on_post_step(safe(_recorder.step))
        _hooks.on_training_end(safe(_recorder.finish))
        lf.register_class(BenchmarkPanel)
    except Exception:
        if _hooks is not None: _hooks.clear()
        _recorder.close()
        _recorder=None
        _hooks=None
        raise

def on_unload():
    global _recorder,_hooks
    if _hooks is not None:
        _hooks.clear()
        _hooks=None
    try:
        lf.unregister_class(BenchmarkPanel)
    finally:
        if _recorder is not None:
            _recorder.close()
            _recorder=None
