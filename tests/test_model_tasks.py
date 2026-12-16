"""Small CPU forward/backward checks for the additional task heads."""
import importlib

import pytest
import torch

from run import build_parser


COMMON = """Autoformer Crossformer DLinear ETSformer FEDformer FiLM Informer LightTS
MICN MSGNet Nonstationary_Transformer PatchTST Pyraformer Reformer SegRNN
TimeFilter TimeMixer TimesNet Transformer iTransformer""".split()
TASKS = {
    "classification": COMMON + ["MambaSingleLayer"],
    "imputation": COMMON + ["TiDE"],
    "anomaly_detection": COMMON + ["KANAD"],
    "short_term_forecast": COMMON + """FreTS Mamba MambaSimple MultiPatchFormer
        SCINet TSMixer TemporalFusionTransformer TiDE TimeXer WPMixer""".split(),
}


@pytest.mark.parametrize("task,name", [(t, m) for t, models in TASKS.items() for m in models])
def test_additional_tasks(task, name):
    torch.manual_seed(2021)
    args = build_parser().parse_args([
        "--task_name", task, "--is_training", "1", "--model_id", "test",
        "--model", name, "--data", "ETTh1", "--d_model", "32", "--d_ff", "32",
        "--n_heads", "4", "--no_use_gpu", "--d_layers", "2",
        "--down_sampling_layers", "3", "--down_sampling_window", "2",
        "--down_sampling_method", "avg",
    ])
    args.num_class = 3
    args.device = torch.device("cpu")
    args.pred_len = 0
    x = torch.randn(2, 96, 7)
    expected = x.shape
    marks = decoder = mask = None
    if task == "classification":
        marks = torch.ones(2, 96)
        expected = (2, 3)
    elif task == "imputation":
        marks = torch.randn(2, 96, 4)
        mask = (torch.rand_like(x) > .15).float()
    elif task == "short_term_forecast":
        args.data = "m4"
        args.enc_in = args.dec_in = args.c_out = 1
        horizon = 48 if name == "MultiPatchFormer" else 13
        args.seq_len = 2 * horizon
        args.label_len = args.pred_len = args.seg_len = horizon
        x = torch.randn(2, args.seq_len, 1)
        decoder = torch.randn_like(x)
        expected = (2, horizon, 1)
    model = importlib.import_module("models." + name).Model(args)
    inputs = [x, marks, decoder, None]
    if mask is not None:
        inputs.append(mask)
    output = model(*inputs)
    assert output.shape == expected and output.isfinite().all()
    output.square().mean().backward()


@pytest.mark.parametrize("name", ["MSGNet", "TimesNet"])
def test_constant_signal_periods(name):
    periods = importlib.import_module("models." + name).FFT_for_Period
    x = torch.zeros(2, 8, 3)
    values, weights = periods(x, 4)
    assert sorted(values) == [2, 2, 4, 8]
    assert not weights.any()
    with pytest.raises(ValueError, match="top_k"):
        periods(x, 5)


@pytest.mark.parametrize("length", [15, 16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_etsformer_frequency_selection(length, device):
    from layers.ETSformer_EncDec import FourierLayer

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    t = torch.arange(length + 3, device=device)
    expected = torch.cos(2 * torch.pi * t[:, None] * torch.tensor([1, 3], device=device) / length)
    x = expected[:length].unsqueeze(0).requires_grad_()
    y = FourierLayer(2, 3, k=1)(x)
    torch.testing.assert_close(y, expected.unsqueeze(0), atol=1e-5, rtol=1e-5)
    y.square().mean().backward()
    assert x.grad.isfinite().all()


def test_wpmixer_embedding_dropout():
    from models import WPMixer

    args = build_parser().parse_args([
        "--task_name", "long_term_forecast", "--is_training", "1", "--model_id", "test",
        "--model", "WPMixer", "--data", "ETTh1", "--d_model", "32", "--dropout", "0.4",
        "--wp_embed_dropout", "0.15", "--no_use_gpu",
    ])
    args.device = torch.device("cpu")
    core = WPMixer.Model(args).wpmixerCore
    assert core.dropout == 0.4
    assert core.embedding_dropout == 0.15
    rates = {layer.p for layer in core.modules() if isinstance(layer, torch.nn.Dropout)}
    assert {0.15, 0.4} <= rates
