import argparse
import os
import torch
import torch.backends
from utils.print_args import print_args
import random
import numpy as np


def build_parser():
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    parser.add_argument("--pretrained_path", help="Local model directory or TiRex checkpoint (trusted files only)")

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--tv_dt', type=int, default=0, help='whether to use time variant dt for MambaSL')
    parser.add_argument('--tv_B', type=int, default=0, help='whether to use time variant B for MambaSL')
    parser.add_argument('--tv_C', type=int, default=0, help='whether to use time variant C for MambaSL')
    parser.add_argument('--use_D', type=int, default=0, help='whether to use D for MambaSL')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--head_dropout', type=float, default=None, help='PatchTST forecast head dropout')
    parser.add_argument('--micn_mode', type=str, default='regre', choices=['regre', 'mean'], help='MICN trend-cyclical prediction: linear regression or mean (paper reports both)')
    parser.add_argument('--cf_seg_len', type=int, default=12, help='Crossformer segment length L_seg (paper grid: 6, 12, 24); routers c come from --factor (paper: 10)')
    parser.add_argument('--fed_version', type=str, default='Fourier', choices=['Fourier', 'Wavelets'], help='FEDformer frequency block: FEDformer-f or FEDformer-w')
    parser.add_argument('--fed_modes', type=int, default=64, help='FEDformer number of selected modes M (paper: 64)')
    parser.add_argument('--fed_mode_select', type=str, default='random', choices=['random', 'low'], help='FEDformer mode selection')
    parser.add_argument('--fed_L', type=int, default=3, help='FEDformer-w: coarsest levels left undecomposed (paper: 3)')
    parser.add_argument('--patchtst_paper', type=int, default=1, help='PatchTST: learnable position encoding and BatchNorm in the encoder layers (paper); 0 for the TSLib variant')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    parser.add_argument('--etth_protocol', choices=['tslib', 'frets'], default='tslib',
                        help='ETTh split and scaler: official calendar or FreTS 70/20/10 min-max')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function: MSE, MAE, SmoothL1, Huber or TFMAE')
    parser.add_argument('--vali_loss', type=str, default='', help='loss for validation / early stopping; empty = same as --loss')
    parser.add_argument('--loss_weight', type=str, default='none', choices=['none', 'arctan'],
                        help='weight over the horizon applied to the loss (xPatch: arctan)')
    parser.add_argument('--huber_delta', type=float, default=0.5, help='Huber loss delta (DUET/TFB: 0.5)')
    parser.add_argument('--tf_alpha', type=float, default=0.35, help='TFMAE: weight of the frequency term (TimeBridge)')
    parser.add_argument('--lradj', type=str, default='type1',
                        help='learning rate schedule: constant, segrnn, type1, type2, type3, cosine, sigmoid, TST (one-cycle per batch)')
    parser.add_argument('--pct_start', type=float, default=0.3, help='TST schedule: fraction of steps spent warming up')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', action='store_true', default=True, help='use gpu (default: on)')
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu', help='disable gpu (force cpu)')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', action='store_true', default=False,
                        help='enable dtw metric (time consuming; default: off)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2021, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    parser.add_argument('--wp_embed_dropout', type=float, default=0.1, help='WPMixer patch embedding dropout')
    parser.add_argument('--wp_revin', type=int, default=1, help='WPMixer: RevIN with learnable affine outside and on every coefficient series (paper); 0 for the TSLib variant')
    parser.add_argument('--wp_dfactor', type=int, default=5, help='WPMixer feature expansion')
    parser.add_argument('--wp_tfactor', type=int, default=5, help='WPMixer temporal expansion')

    # DWT
    parser.add_argument('--backbone_model', type=str, default='DLinear',
                        help='model backbone for DWT/CNN branches, e.g., DLinear, TSMixer, Transformer, etc.')
    parser.add_argument('--wavelet', type=str, default='db2', help='DWT: wavelet name (pywt)')
    parser.add_argument('--dwt_level', type=int, default=1, help='DWT: decomposition level')
    parser.add_argument('--dwt_no_decomp', type=int, default=0,
                        help='DWT ablation: 1 = same wrapper without the transform (norm + one branch)')
    parser.add_argument('--mr_norm', type=int, default=1,
                        help='DWT/CNN: instance normalisation around the wrapper; 1 on, 0 off')
    # CNN (learnable filter bank)
    parser.add_argument('--cnn_kernel', type=int, default=4, help='CNN: even filter length')
    parser.add_argument('--cnn_init', type=str, default='db2', help="CNN: filter init, a wavelet name or 'random'")
    parser.add_argument('--cnn_freeze', type=int, default=0, help='CNN: 1 = keep the filters fixed')
    # Graph (node graphs from the GUI, see layers/graph_spec.py)
    parser.add_argument('--graph_spec', type=str, default=None, help='Graph: JSON spec written by the GUI server')

    # models added from their authors' code (see doc/model_audit.md, section 5)
    parser.add_argument('--cycle', type=int, default=0,
                        help='CycleNet/TQNet: cycle length in steps (24 hourly-daily, 168 weekly, 96 / 144 daily for 15 / 10 min)')
    parser.add_argument('--model_type', type=str, default='mlp', choices=['linear', 'mlp'], help='CycleNet/SparseTSF backbone')
    parser.add_argument('--use_revin', type=int, default=1, help='CycleNet/TQNet/xPatch: instance normalisation; 1 on, 0 off')
    parser.add_argument('--period_len', type=int, default=24, help='SparseTSF/TimeBase: period (segment) length')
    parser.add_argument('--cut_freq', type=int, default=0, help='FITS: kept frequencies; 0 = (seq_len // base_T + 1) * H_order + 10')
    parser.add_argument('--base_T', type=int, default=24, help='FITS: base period')
    parser.add_argument('--H_order', type=int, default=2, help='FITS: harmonic order')
    parser.add_argument('--basis_num', type=int, default=6, help='TimeBase: number of basis components')
    parser.add_argument('--use_period_norm', type=int, default=1, help='TimeBase: subtract each period mean')
    parser.add_argument('--use_orthogonal', type=int, default=1, help='TimeBase: orthogonality loss on the basis')
    parser.add_argument('--orthogonal_weight', type=float, default=0.2, help='TimeBase: weight of the orthogonality loss')
    parser.add_argument('--d_core', type=int, default=512, help='SOFTS: dimension of the series core')
    parser.add_argument('--stride', type=int, default=8, help='xPatch: patch stride')
    parser.add_argument('--padding_patch', type=str, default='end', help="xPatch: 'end' pads the input by one stride")
    parser.add_argument('--ma_type', type=str, default='ema', choices=['reg', 'ema', 'dema'], help='xPatch decomposition')
    parser.add_argument('--xp_alpha', type=float, default=0.3, help='xPatch: EMA / DEMA smoothing factor alpha')
    parser.add_argument('--xp_beta', type=float, default=0.3, help='xPatch: DEMA smoothing factor beta')
    parser.add_argument('--begin_order', type=int, default=1, help='TimeKAN: Chebyshev order of the coarsest level')
    parser.add_argument('--period', type=int, default=24, help='TimeBridge: patch length')
    parser.add_argument('--num_p', type=int, default=None, help='TimeBridge: patches after down-sampling; default seq_len // period')
    parser.add_argument('--stable_len', type=int, default=6, help='TimeBridge: moving average length of the patch norm')
    parser.add_argument('--ia_layers', type=int, default=1, help='TimeBridge: integrated attention layers')
    parser.add_argument('--pd_layers', type=int, default=1, help='TimeBridge: patch down-sampling layers')
    parser.add_argument('--ca_layers', type=int, default=0, help='TimeBridge: cointegrated attention layers')
    parser.add_argument('--attn_dropout', type=float, default=0.15, help='TimeBridge: attention dropout')
    parser.add_argument('--hidden_size', type=int, default=256, help='DUET: hidden size of the router')
    parser.add_argument('--num_experts', type=int, default=4, help='DUET: number of linear experts')
    parser.add_argument('--noisy_gating', type=int, default=1, help='DUET: noisy top-k gating during training')
    parser.add_argument('--duet_k', type=int, default=1, help='DUET: experts used per sample')
    parser.add_argument('--CI', type=int, default=1, help='DUET: channel-independent temporal clustering')
    parser.add_argument('--fc_dropout', type=float, default=0.2, help='DUET: dropout of the output head')

    # probabilistic head (models/Prob.py): --model Prob --prob_model <model> --prob_head <kind>
    parser.add_argument('--prob_model', type=str, default='DLinear', help='Prob: the point model it wraps')
    parser.add_argument('--prob_head', type=str, default='quantile', choices=['quantile', 'gaussian', 'student_t'],
                        help='Prob: distribution of the head')
    parser.add_argument('--quantiles', type=float, nargs='+', default=None,
                        help='Prob quantile head: levels (0.5 is always added; default 0.05, 0.10, ..., 0.95)')
    parser.add_argument('--prob_hidden', type=int, default=256, help='Prob: hidden size of the head')

    return parser


if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    args = build_parser().parse_args()
    if args.seed != fix_seed:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)


    if args.task_name == 'long_term_forecast':
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        from exp.exp_imputation import Exp_Imputation
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        from exp.exp_anomaly_detection import Exp_Anomaly_Detection
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        from exp.exp_classification import Exp_Classification
        Exp = Exp_Classification
    elif args.task_name == 'zero_shot_forecast':
        from exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
        Exp = Exp_Zero_Shot_Forecast
    else:
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)
            
            # Override setting for specific model to ensure proper checkpoint naming and logging
            if args.model == 'MambaSingleLayer' and args.task_name == 'classification':
                setting = f'{args.task_name}_CLS_{args.model_id}_{args.model}_{args.data}_ft{args.features}' \
                        + f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_ds{args.d_ff}' \
                        + f'_expand{args.expand}_dc{args.d_conv}_nk{args.num_kernels}' \
                        + f'_tvdt{int(args.tv_dt)}_tvB{int(args.tv_B)}_tvC{int(args.tv_C)}_useD{int(args.use_D)}_{args.des}_{ii}'

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            if args.use_gpu:
                if args.gpu_type == 'mps':
                    torch.backends.mps.empty_cache()
                elif args.gpu_type == 'cuda':
                    torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)
        
        # Override setting for specific model to ensure proper checkpoint naming and logging
        if args.model == 'MambaSingleLayer' and args.task_name == 'classification':
            setting = f'{args.task_name}_CLS_{args.model_id}_{args.model}_{args.data}_ft{args.features}' \
                    + f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_ds{args.d_ff}' \
                    + f'_expand{args.expand}_dc{args.d_conv}_nk{args.num_kernels}' \
                    + f'_tvdt{args.tv_dt}_tvB{args.tv_B}_tvC{args.tv_C}_useD{int(args.use_D)}_{args.des}_{ii}'

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.use_gpu:
            if args.gpu_type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
