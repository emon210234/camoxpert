"""Config tests that need no torch (run on the laptop):  python3 -m pytest -q tests/test_configs_light.py"""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("cx_config", os.path.join(ROOT, "src", "camoxpert", "config.py"))
cx_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cx_config)


def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, p + k + "."))
        else:
            out[p + k] = v
    return out


def _load(name):
    return cx_config.load_config(os.path.join(ROOT, "configs", name))


def test_r10_equals_r0_except_loss():
    r0, r10 = _flat(_load("r0_zoomnext_b5.py")), _flat(_load("r10_zoomnext_iou_ssim.py"))
    diff = {k for k in set(r0) | set(r10) if r0.get(k) != r10.get(k)}
    assert diff == {"run_name", "loss.iou", "loss.ssim"}
    assert _load("r10_zoomnext_iou_ssim.py")["loss"] == dict(bce=1.0, iou=0.5, ssim=0.3, edge=0.0, ual=1.0, aux=0.0)
