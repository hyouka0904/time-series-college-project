"""exp_basic keeps a CUDA_VISIBLE_DEVICES set by a scheduler.  python -m pytest tests/test_device.py"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exp.exp_basic import Exp_Basic  # noqa: E402


def acquire(env):
    saved = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        if env is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = env
        obj = Exp_Basic.__new__(Exp_Basic)
        obj.args = SimpleNamespace(use_gpu=True, gpu_type='cuda', gpu=0, use_multi_gpu=False, devices='0')
        obj._acquire_device()  # only builds a torch.device, no CUDA call
        return os.environ.get('CUDA_VISIBLE_DEVICES')
    finally:
        if saved is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = saved


def test_pinned_card_is_kept():
    assert acquire('3') == '3'


def test_unset_still_follows_gpu_flag():
    assert acquire(None) == '0'
