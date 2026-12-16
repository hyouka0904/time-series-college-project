import torch
from torch import nn
from tirex import TiRexZero


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        source = getattr(configs, "pretrained_path", None) or "NX-AI/TiRex"
        self.model = TiRexZero.from_pretrained(source, backend="torch", device=str(configs.device))
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        outputs = []
        for i in range(x_enc.shape[-1]):
            quantiles, output = self.model.forecast(x_enc[...,i], prediction_length=self.pred_len)
            outputs.append(output)
        dec_out = torch.stack(outputs, dim=-1).to(x_enc.device)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
