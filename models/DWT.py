import torch
import torch.nn as nn
from layers.DWT_Decomposition import Decomposition as DWT_Decomposition
from copy import deepcopy


class ResolutionBranch(nn.Module):

    def __init__(self, args, input_seq, pred_seq, backbone_model):
        super(ResolutionBranch, self).__init__()
        self.args = deepcopy(args)
        self.args.seq_len = input_seq
        self.args.pred_len = pred_seq
        self.model = backbone_model.Model(self.args).float()

    def forward(self, x):
        # x: [B, C, L] -> [B, L, C]
        x = x.transpose(1, 2)
        # fake decoder input (same shape pattern as WPMixer)
        B, L, C = x.shape
        dec_inp = torch.zeros((B, self.args.label_len + self.args.pred_len, C)).to(x.device)
        dec_inp[:, :self.args.label_len, :] = x[:, -self.args.label_len:, :]
        out = self.model(x, None, dec_inp, None)
        # output: [B, pred_len, C] -> [B, C, pred_len]
        return out.transpose(1, 2)


class DWTCore(nn.Module):
    """
    Core logic for DWT-based multi-resolution forecasting.
    """
    def __init__(self, args):
        super(DWTCore, self).__init__()
        self.args = args
        self.device = args.device
        self.batch_size = args.batch_size
        self.channel = args.c_out
        self.d_model = args.d_model

        # Build DWT decomposition module
        self.decomp = DWT_Decomposition(
            input_length=args.seq_len,
            pred_length=args.pred_len,
            wavelet_name='db2',
            level=1,
            batch_size=self.batch_size,
            channel=self.channel,
            d_model=self.d_model,
            device=self.device,
            no_decomposition=False,
            use_amp=args.use_amp
        )

        self.input_w_dim = self.decomp.input_w_dim
        self.pred_w_dim = self.decomp.pred_w_dim

        # import backbone dynamically
        from models import DLinear, TSMixer, Transformer, Autoformer, TimeMixer, iTransformer
        backbone_dict = {
            'DLinear': DLinear,
            'TSMixer': TSMixer,
            'Transformer': Transformer,
            'Autoformer': Autoformer,
            'TimeMixer': TimeMixer,
            'iTransformer': iTransformer,
        }
        assert args.backbone_model in backbone_dict.keys(), f"Unsupported backbone: {args.backbone_model}"
        backbone_model = backbone_dict[args.backbone_model]

        # one ResolutionBranch per subband
        self.resolution_branches = nn.ModuleList([
            ResolutionBranch(args, self.input_w_dim[i], self.pred_w_dim[i], backbone_model)
            for i in range(len(self.input_w_dim))
        ])

    def forward(self, x):
        # x: [B, L, C] -> [B, C, L]
        x = x.transpose(1, 2)
        xA, xD = self.decomp.transform(x)
        yA = self.resolution_branches[0](xA)
        yD = [self.resolution_branches[i + 1](xD[i]) for i in range(len(xD))]
        y = self.decomp.inv_transform(yA, yD)
        return y.transpose(1, 2)[:, -self.args.pred_len:, :]


class Model(nn.Module):

    def __init__(self, args):
        super(Model, self).__init__()
        self.args = args
        self.task_name = args.task_name
        self.core = DWTCore(args)

    def forecast(self, x_enc, x_mark_enc, x_dec, batch_y_mark):
        means = x_enc.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = (x_enc - means) / stdev

        pred = self.core(x_enc)
        pred = pred[:, :, -self.args.c_out:]
        dec_out = pred * stdev[:, 0].unsqueeze(1) + means[:, 0].unsqueeze(1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        else:
            raise NotImplementedError("Only forecasting tasks are supported for DWT model.")
