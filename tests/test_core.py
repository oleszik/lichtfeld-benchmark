import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from benchmark_core.metrics import score, evaluate, index_images
from benchmark_core.reporting import build_report
from benchmark_core.telemetry import Recorder
from cli import compare_runs

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
    def tearDown(self):
        self.temp.cleanup()
    def test_identity(self):
        a=np.random.default_rng(42).random((20,21,3))
        r=score(a,a)
        self.assertIsNone(r["psnr_db"])
        self.assertTrue(r["psnr_infinite"])
        self.assertAlmostEqual(r["ssim"],1.)
    def test_known_constant(self):
        a=np.zeros((20,20,3)); b=np.full_like(a,.1)
        r=score(a,b)
        self.assertAlmostEqual(r["psnr_db"],20.)
        self.assertAlmostEqual(r["ssim"],.0001/.0101)
    def test_bad_shape(self):
        with self.assertRaises(ValueError): score(np.zeros((12,12,3)),np.zeros((11,12,3)))
    def test_pairing_reports_and_compare(self):
        ref,ren=self.root/"ref",self.root/"ren"
        ref.mkdir();ren.mkdir()
        a=Image.new("RGB",(20,20),"red")
        a.save(ref/"one.png");a.save(ren/"one.jpg")
        a.save(ref/"missing.png");a.save(ren/"extra.png")
        a.save(ref/"wrong.png");Image.new("RGB",(21,20)).save(ren/"wrong.png")
        out=self.root/"run"
        result=evaluate(ref,ren,out,"held_out")
        self.assertEqual(result["paired_count"],1)
        self.assertEqual(result["missing_renders"],["missing"])
        self.assertEqual(result["extra_renders"],["extra"])
        self.assertEqual(result["errors"][0]["image"],"wrong")
        build_report(out)
        self.assertIn("Image quality",(out/"report.html").read_text())
        self.assertTrue((out/"pair-01-original.jpg").is_file())
        compare_runs([out],self.root/"compare.csv")
        with (self.root/"compare.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["split"],"held_out")
    def test_duplicates(self):
        a=Image.new("RGB",(11,11))
        a.save(self.root/"x.png");a.save(self.root/"x.jpg")
        with self.assertRaises(ValueError): index_images(self.root)
    def test_recorder(self):
        def fake(seconds):
            return [{"seconds":seconds,"gpu_uuid":"g1","gpu_name":"GPU","used_mib":123,"total_mib":1000}]
        r=Recorder(self.root,period=.02,iterations_per_sample=5,sampler=fake)
        try:
            r.start({"iteration":0,"loss":1.0,"num_splats":10,"iterations":10})
            time.sleep(.08)
            r.step({"iteration":5,"loss":.5,"num_splats":15,"iterations":10})
            r.finish({"iteration":10,"loss":.1,"num_splats":20,"iterations":10,"terminal_state":"completed"})
            r.close()
            path=next(self.root.iterdir())
            result=json.loads((path/"training.json").read_text())
            self.assertEqual(result["gpu"][0]["peak_used_mib"],123)
            self.assertEqual(result["terminal_state"],"completed")
            self.assertEqual(result["sample_count"],3)
            self.assertEqual(result["final_gaussians"],20)
            self.assertTrue((path/"report.html").is_file())
        finally: r.close()
    def test_unavailable_gpu_is_missing(self):
        def unavailable(seconds): raise FileNotFoundError("nvidia-smi")
        r=Recorder(self.root,period=.02,sampler=unavailable)
        try:
            r.start({"iteration":0})
            time.sleep(.06)
            r.finish({"iteration":1,"terminal_state":"failed"})
            r.close()
            result=json.loads(next(self.root.glob("*/training.json")).read_text())
            self.assertEqual(result["gpu"],[])
            self.assertIn("FileNotFoundError",result["gpu_sampling_errors"])
            self.assertEqual(result["terminal_state"],"failed")
        finally: r.close()

if __name__=="__main__": unittest.main()
