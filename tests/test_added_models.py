"""CPU checks for the models ported from their authors' code (doc/model_audit.md, section 5)."""
import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from run import build_parser

# model -> extra command-line arguments it needs for a 96 -> 96 run on 7 channels
MODELS = {
    "CycleNet": ["--cycle", "24"],
    "TQNet": ["--cycle", "24"],
    "SparseTSF": [],
    "FITS": [],
    "TimeBase": [],
    "SOFTS": [],
    "xPatch": [],
    "TimeKAN": ["--down_sampling_layers", "2", "--down_sampling_window", "2", "--e_layers", "1"],
    "TimeBridge": ["--ca_layers", "1", "--num_p", "2"],
    "DUET": ["--num_experts", "3", "--duet_k", "2"],
}


def make_args(name, extra=()):
    args = build_parser().parse_args([
        "--task_name", "long_term_forecast", "--is_training", "1", "--model_id", "test", "--model", name,
        "--data", "ETTh1", "--seq_len", "96", "--label_len", "48", "--pred_len", "96",
        "--enc_in", "7", "--dec_in", "7", "--c_out", "7", "--d_model", "32", "--d_ff", "32", "--n_heads", "4",
        "--no_use_gpu", *MODELS[name], *extra])
    args.device = torch.device("cpu")
    return args


def batch(args, b=4):
    x = torch.randn(b, args.seq_len, args.enc_in)
    marks = torch.rand(b, args.seq_len, 4) - 0.5
    if args.model in ("CycleNet", "TQNet"):
        start = torch.randint(0, 1000, (b, 1)).float()
        marks = torch.cat([marks, (start + torch.arange(args.seq_len)) .unsqueeze(-1) % args.cycle], -1)
    dec = torch.zeros(b, args.label_len + args.pred_len, args.enc_in)
    return x, marks, dec, None


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_backward(name):
    torch.manual_seed(0)
    args = make_args(name)
    model = importlib.import_module("models." + name).Model(args)
    model.train()
    out = model(*batch(args))
    out = out[:, -args.pred_len:, :]
    assert out.shape == (4, args.pred_len, args.c_out) and out.isfinite().all()
    loss = out.square().mean() + (getattr(model, "aux_loss", None) or 0)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    with torch.no_grad():
        assert model(*batch(args))[:, -args.pred_len:].shape == out.shape
    if hasattr(model, "aux_loss"):
        assert model.aux_loss is None  # the training loop must not add it outside training


@pytest.mark.parametrize("name", ["TimeBase", "DUET"])
def test_aux_loss_only_in_training(name):
    args = make_args(name)
    model = importlib.import_module("models." + name).Model(args).train()
    model(*batch(args))
    assert model.aux_loss is not None and model.aux_loss.dim() == 0 and model.aux_loss >= 0


def test_cycle_index_matches_authors_loader():
    """The authors pass (row of s_end) % cycle; we rebuild it from the first input row's index."""
    from data_provider.data_loader import add_cycle_index
    from models.CycleNet import cycle_start

    args = SimpleNamespace(cycle=24, model="CycleNet")
    border1, border2, seq_len = 8545, 11425, 96
    stamp = add_cycle_index(args, np.zeros((border2 - border1, 4)), border1, border2)
    assert stamp.shape == (border2 - border1, 5)
    authors = (np.arange(border2) % 24)[border1:border2]
    for s_begin in (0, 5, 100):
        marks = torch.tensor(stamp[None, s_begin:s_begin + seq_len], dtype=torch.float32)
        assert cycle_start(marks, seq_len, 24).item() == authors[s_begin + seq_len]
    # other models keep their marks
    assert add_cycle_index(SimpleNamespace(cycle=24, model="DLinear"), np.zeros((3, 4)), 0, 3).shape == (3, 4)


def test_losses_and_schedules():
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    exp = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
    exp.device = torch.device("cpu")
    pred, true = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    exp.args = SimpleNamespace(loss="TFMAE", tf_alpha=0.35, pred_len=5, loss_weight="none")
    f = torch.fft.rfft(pred, dim=1) - torch.fft.rfft(true, dim=1)
    want = 0.65 * (pred - true).abs().mean() + 0.35 * f.abs().mean()
    assert torch.allclose(exp._select_criterion()(pred, true), want)
    exp.args = SimpleNamespace(loss="MAE", pred_len=5, loss_weight="arctan")
    w = torch.tensor([1 + math.pi / 4 - math.atan(i + 1) for i in range(5)]).view(1, -1, 1)
    assert torch.allclose(exp._select_criterion()(pred, true), (pred * w - true * w).abs().mean())
    exp.args = SimpleNamespace(loss="Huber", huber_delta=0.5, pred_len=5, loss_weight="none")
    assert torch.allclose(exp._select_criterion()(pred, true), torch.nn.HuberLoss(delta=0.5)(pred, true))
    assert torch.allclose(exp._select_criterion("MSE")(pred, true), ((pred - true) ** 2).mean())

    from utils.tools import adjust_learning_rate
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    adjust_learning_rate(opt, 10, SimpleNamespace(lradj="sigmoid", learning_rate=1e-3))
    assert 0 < opt.param_groups[0]["lr"] < 1e-3
    with pytest.raises(ValueError):
        adjust_learning_rate(opt, 1, SimpleNamespace(lradj="nope", learning_rate=1e-3))


def test_sparsetsf_rejects_bad_period():
    with pytest.raises(AssertionError):
        importlib.import_module("models.SparseTSF").Model(make_args("SparseTSF", ["--period_len", "25"]))
