import torch
from torch import nn
from chronos import BaseChronosPipeline


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        source = getattr(configs, "pretrained_path", None) or "amazon/chronos-bolt-base"
        self.model = BaseChronosPipeline.from_pretrained(
            source,
            device_map=str(configs.device),  # use "cpu" for CPU inference and "mps" for Apple Silicon
            torch_dtype=torch.float32,
        )
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        outputs = []
        for i in range(x_enc.shape[-1]):
            output = self.model.predict(x_enc[...,i], prediction_length=self.pred_len)
            output = output.mean(dim=1)
            outputs.append(output)
        dec_out = torch.stack(outputs, dim=-1)

        return dec_out.to(x_enc.device)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
