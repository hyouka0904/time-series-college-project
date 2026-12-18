from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler
import math
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self, name=None):
        loss = (name or self.args.loss).upper()
        if loss == "SMOOTHL1":  # WPMixer paper
            base = nn.SmoothL1Loss()
        elif loss == "HUBER":  # DUET (TFB uses delta 0.5)
            base = nn.HuberLoss(delta=getattr(self.args, 'huber_delta', 0.5))
        elif loss == "TFMAE":  # TimeBridge: (1 - a) * MAE in time + a * MAE of the rFFT along time
            a = getattr(self.args, 'tf_alpha', 0.35)

            def base(pred, true):
                f = torch.fft.rfft(pred, dim=1) - torch.fft.rfft(true, dim=1)
                return (1 - a) * (pred - true).abs().mean() + a * f.abs().mean()
        else:
            base = nn.L1Loss() if loss == "MAE" else nn.MSELoss()
        if getattr(self.args, 'loss_weight', 'none') == 'arctan':
            # xPatch: weight step i of the horizon by 1 + pi/4 - arctan(i + 1), applied to both sides
            w = torch.tensor([1 + math.pi / 4 - math.atan(i + 1) for i in range(self.args.pred_len)],
                             dtype=torch.float32, device=self.device).view(1, -1, 1)
            return lambda pred, true: base(pred * w, true * w)
        return base

    def _aux_loss(self):
        # models with an extra training loss (TimeBase orthogonality, DUET expert balance) leave it in .aux_loss
        aux = getattr(self.model, 'aux_loss', None)
        return aux if (aux is not None and self.model.training) else 0.0
 

    def _prob(self):
        """The model's probabilistic loss (models/Prob.py), or None for point models."""
        return getattr(getattr(self.model, 'module', self.model), 'prob_loss', None)

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                prob = self._prob()
                if prob is not None and not getattr(self.args, 'vali_loss', ''):
                    loss = prob(true, f_dim)  # early stopping on the training objective
                else:
                    loss = criterion(pred, true)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        vali_criterion = self._select_criterion(getattr(self.args, 'vali_loss', '') or None)
        scheduler = None
        if self.args.lradj == 'TST':  # PatchTST-style one-cycle schedule, stepped every batch
            scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim, steps_per_epoch=train_steps,
                                                pct_start=self.args.pct_start, epochs=self.args.train_epochs,
                                                max_lr=self.args.learning_rate)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        epoch_times = []
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                with torch.cuda.amp.autocast(enabled=self.args.use_amp):
                    inputs = (batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if self.args.model == "TimeFilter":
                        outputs, aux = self.model(*inputs, return_aux=True)
                        penalty = 0.05 * aux.mean()
                    else:
                        outputs = self.model(*inputs)
                        penalty = self._aux_loss()
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    prob = self._prob()
                    loss = (prob(batch_y, f_dim) if prob is not None else criterion(outputs, batch_y)) + penalty
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                if scheduler is not None:
                    scheduler.step()

            epoch_times.append(time.time() - epoch_time)
            print("Epoch: {} cost time: {}".format(epoch + 1, epoch_times[-1]))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, vali_criterion)
            test_loss = self.vali(test_data, test_loader, vali_criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if scheduler is None:
                adjust_learning_rate(model_optim, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        self._write_cost(setting, epoch_times)
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def _write_cost(self, setting, epoch_times):
        # One line per run: trainable parameters, mean seconds per training epoch, epochs run, peak GPU memory.
        params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        peak = torch.cuda.max_memory_allocated(self.device) / 2 ** 20 if self.device.type == 'cuda' else 0.0
        with open('cost_long_term_forecast.txt', 'a') as f:
            f.write('{} params:{} epoch_s:{:.3f} epochs:{} peak_mem_mb:{:.1f}\n'.format(
                setting, params, float(np.mean(epoch_times)) if epoch_times else 0.0, len(epoch_times), peak))

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        prob = self._prob() is not None
        if prob:  # streamed: all quantiles of all windows would not fit in memory at long horizons
            pm = getattr(self.model, 'module', self.model)
            levels = list(pm.levels)
            lo_l, hi_l = (0.1, 0.9) if {0.1, 0.9} <= set(levels) else (levels[0], levels[-1])
            pin = np.zeros(len(levels))
            cover = width = count = 0.0
            q_los, q_his = [], []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                inverse = test_data.scale and self.args.inverse
                if prob:
                    qt = pm.quantiles(levels).detach()  # [B, P, C, Q], on the device
                    if not inverse:  # metrics on the device; only the central interval goes to the CPU
                        qt, yt = qt[:, :, f_dim:].float(), batch_y[:, :, f_dim:, None].float()
                        lv = torch.tensor(levels, device=qt.device)
                        d = yt - qt
                        pin += torch.maximum(lv * d, (lv - 1) * d).sum(dim=(0, 1, 2)).double().cpu().numpy()
                        q_lo, q_hi = qt[..., levels.index(lo_l)], qt[..., levels.index(hi_l)]
                        cover += ((yt[..., 0] >= q_lo) & (yt[..., 0] <= q_hi)).sum().item()
                        width += (q_hi - q_lo).sum().item()
                        count += q_lo.numel()
                        q_los.append(q_lo.cpu().numpy())
                        q_his.append(q_hi.cpu().numpy())
                    else:
                        qs = qt.cpu().numpy()
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if inverse:
                    shape = batch_y.shape

                    def inv(a, shape=shape):
                        if a.shape[-1] != shape[-1]:
                            a = np.tile(a, [1, 1, int(shape[-1] / a.shape[-1])])
                        return test_data.inverse_transform(a.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    outputs = inv(outputs)
                    if prob:
                        qs = np.stack([inv(qs[..., k]) for k in range(qs.shape[-1])], -1)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
                if prob and inverse:  # same metrics in the original units
                    qs, yt = qs[:, :, f_dim:], batch_y[:, :, f_dim:, None]
                    lv = np.asarray(levels)
                    d = yt - qs
                    pin += np.maximum(lv * d, (lv - 1) * d).reshape(-1, len(levels)).sum(0)
                    q_lo, q_hi = qs[..., levels.index(lo_l)], qs[..., levels.index(hi_l)]
                    cover += float(((yt[..., 0] >= q_lo) & (yt[..., 0] <= q_hi)).sum())
                    width += float((q_hi - q_lo).sum())
                    count += q_lo.size
                    q_los.append(q_lo)
                    q_his.append(q_hi)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        extra = ''
        if prob:
            # CRPS from the quantile grid: 2 x mean pinball loss over the levels (GluonTS / ProbTS style, unnormalised;
            # equals MAE for a point forecast). Coverage / width of the central interval [lo_l, hi_l].
            crps = float(2 * (pin / count).mean())
            nominal = int(round((hi_l - lo_l) * 100))
            extra = ', crps:{}, cov{n}:{}, width{n}:{}'.format(crps, cover / count, width / count, n=nominal)
            np.save(folder_path + 'q_lo.npy', np.concatenate(q_los, 0))
            np.save(folder_path + 'q_hi.npy', np.concatenate(q_his, 0))
            np.save(folder_path + 'prob_metrics.npy', np.array([crps, cover / count, width / count, lo_l, hi_l]))
        print('mse:{}, mae:{}, dtw:{}{}'.format(mse, mae, dtw, extra))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}{}'.format(mse, mae, dtw, extra))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return
