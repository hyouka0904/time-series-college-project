"""
DWT wrapper: one-level (or multi-level) discrete wavelet transform in front of any backbone.

x --DWT--> (cA, cD_1..cD_J) --one backbone per sub-band--> predicted sub-bands --IDWT--> forecast

Arguments (run.py):
  --backbone_model   backbone used in every branch (see layers/MultiRes_Branch.SUPPORTED_BACKBONES)
  --wavelet          wavelet name for pywt (default db2)
  --dwt_level        decomposition level J (default 1)
  --dwt_no_decomp 1  ablation: same pipeline without the transform (one branch on the raw series)
  --mr_norm 0/1      instance normalisation around the whole wrapper (default 1)
"""
import torch.nn as nn

from layers.DWT_Decomposition import Decomposition as DWT_Decomposition
from layers.MultiRes_Branch import ResolutionBranch, InstanceNorm, load_backbone


class DWTCore(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.decomp = DWT_Decomposition(
            input_length=args.seq_len,
            pred_length=args.pred_len,
            wavelet_name=getattr(args, 'wavelet', 'db2'),
            level=getattr(args, 'dwt_level', 1),
            batch_size=args.batch_size,
            channel=args.enc_in,
            d_model=args.d_model,
            device=args.device,
            no_decomposition=bool(getattr(args, 'dwt_no_decomp', 0)),
            use_amp=args.use_amp,
        )
        self.input_w_dim = self.decomp.input_w_dim
        self.pred_w_dim = self.decomp.pred_w_dim

        backbone = load_backbone(args.backbone_model)
        self.resolution_branches = nn.ModuleList([
            ResolutionBranch(args, self.input_w_dim[i], self.pred_w_dim[i], backbone)
            for i in range(len(self.input_w_dim))
        ])

    def forward(self, x):
        x = x.transpose(1, 2)  # [B, C, L]
        xA, xD = self.decomp.transform(x)
        yA = self.resolution_branches[0](xA)
        yD = [self.resolution_branches[i + 1](xD[i]) for i in range(len(xD))]
        y = self.decomp.inv_transform(yA, yD)
        return y.transpose(1, 2)[:, -self.args.pred_len:, :]  # [B, pred_len, C]


class Model(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.task_name = args.task_name
        self.use_norm = bool(getattr(args, 'mr_norm', 1))
        self.norm = InstanceNorm()
        self.core = DWTCore(args)

    def forecast(self, x_enc):
        if self.use_norm:
            x_enc = self.norm.norm(x_enc)
        pred = self.core(x_enc)[:, :, -self.args.c_out:]
        if self.use_norm:
            pred = self.norm.denorm(pred, self.args.c_out)
        return pred

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x_enc)
        raise NotImplementedError("Only forecasting tasks are supported for DWT model.")
