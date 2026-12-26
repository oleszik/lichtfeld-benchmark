"""Simulated host contract smoke test; not a native application test."""
import importlib.util
import pathlib
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

class Hooks:
    def __init__(self): self.callbacks={}
    def on_training_start(self, fn): self.callbacks["start"]=fn
    def on_post_step(self, fn): self.callbacks["step"]=fn
    def on_training_end(self, fn): self.callbacks["end"]=fn
    def clear(self): self.callbacks.clear()

class UI:
    def heading(self,x): pass
    def text(self,x): pass
    def text_disabled(self,x): pass
    def input_text_with_hint(self,*args): return False,args[-1]
    def button_styled(self,*args): return False
    def checkbox(self,*args): return False,args[-1]
    def separator(self): pass

class HostAdapterTest(unittest.TestCase):
    def test_load_draw_hooks_unload(self):
        host=types.ModuleType("lichtfeld")
        classes=[]
        host.ui=types.SimpleNamespace(Panel=object,PanelSpace=types.SimpleNamespace(MAIN_PANEL_TAB=1))
        host.ControlSession=Hooks
        host.register_class=classes.append
        host.unregister_class=classes.remove
        name="test_lichtfeld_benchmark"
        path=pathlib.Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location(name,path/"__init__.py",submodule_search_locations=[str(path)])
        plugin=importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules,{"lichtfeld":host,name:plugin}):
            spec.loader.exec_module(plugin)
            plugin._DEFAULT=pathlib.Path(root)
            plugin.on_load()
            hooks=plugin._hooks
            try:
                self.assertEqual(len(classes),1)
                classes[0]().draw(UI())
                hooks.callbacks["start"]({"iteration":0,"loss":1,"num_splats":5,"iterations":100})
                hooks.callbacks["step"]({"iteration":100,"loss":.25,"num_splats":10,"iterations":100})
                hooks.callbacks["end"]({"iteration":100,"loss":.25,"num_splats":10,"iterations":100,"terminal_state":"completed"})
            finally:
                plugin.on_unload()
            self.assertFalse(classes)
            self.assertFalse(hooks.callbacks)
            self.assertEqual(len(list(pathlib.Path(root).glob("*/report.html"))),1)

if __name__=="__main__": unittest.main()
