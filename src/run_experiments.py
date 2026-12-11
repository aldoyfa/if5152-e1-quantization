import json
import time
import warnings

import pandas as pd
import torch

from .config import Settings, ensure_dirs, get_environment_info, seed_everything
from .data import get_cifar10_loaders
from .models import count_parameters, evaluate_torch_model, train_fp32_model
from .onnx_utils import (
    benchmark_onnx_latency,
    benchmark_torch_latency,
    evaluate_onnx_model,
    export_fp32_onnx,
    inspect_onnx_graph,
    quantize_onnx_static,
)
from .quantization import (
    extract_folded_fp32_from_qat,
    run_pytorch_ptq,
    train_pytorch_qat,
)
from .sensitivity import (
    analyze_layer_distributions,
    run_mixed_precision_ablation,
    run_onnx_layer_sensitivity,
)

warnings.filterwarnings('ignore')


def run_all_experiments(cfg: Settings = Settings) -> dict:
    ensure_dirs(cfg)
    seed_everything(cfg.SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cpu = torch.device('cpu')

    env_info = get_environment_info()
    (cfg.RESULTS_DIR / 'environment.json').write_text(json.dumps(env_info, indent=2))
    print(f'Device : {device} ({env_info["gpu_name"]})')

    loaders = get_cifar10_loaders(cfg)
    print(f'Splits : {loaders["sizes"]}')

    ort_summary_rows = []
    backend_rows = []
    gpu_gap_rows = []
    calib_rows = []
    overflow_rows = []
    histories = {}
    graph_stats = {}

    for model_name in cfg.MODELS:
        print(f'\n=== {model_name} ===')
        seed_everything(cfg.SEED)

        fp32_ckpt = cfg.CHECKPOINT_DIR / f'{model_name}_fp32.pt'
        fp32_model, fp32_hist = train_fp32_model(
            model_name, loaders, device, cfg=cfg, checkpoint_path=fp32_ckpt
        )
        fp32_test_torch = evaluate_torch_model(fp32_model, loaders['test'], device)
        n_params = count_parameters(fp32_model)
        print(
            f'FP32 trained : val={fp32_hist["best_val_top1"]:.2f}% '
            f'test={fp32_test_torch["top1"]:.2f}% '
            f'time={fp32_hist["total_time_s"]:.1f}s '
            f'vram={fp32_hist["peak_vram_mb"]:.0f}MB'
        )

        fp32_raw = cfg.ONNX_DIR / f'{model_name}_fp32_raw.onnx'
        fp32_onnx = cfg.ONNX_DIR / f'{model_name}_fp32.onnx'
        if not fp32_onnx.exists():
            export_fp32_onnx(fp32_model, fp32_raw, fp32_onnx)

        ptq_pertensor_onnx = cfg.ONNX_DIR / f'{model_name}_ptq_pertensor_int8.onnx'
        ptq_perchannel_onnx = cfg.ONNX_DIR / f'{model_name}_ptq_perchannel_int8.onnx'
        quantize_onnx_static(
            fp32_onnx, ptq_pertensor_onnx, loaders['calib'], per_channel=False, reduce_range=True
        )
        quantize_onnx_static(
            fp32_onnx, ptq_perchannel_onnx, loaders['calib'], per_channel=True, reduce_range=True
        )

        qat_fbgemm_ckpt = cfg.CHECKPOINT_DIR / f'{model_name}_qat_fbgemm.pt'
        qat_fbgemm_model, qat_fbgemm_conv, qat_fbgemm_hist = train_pytorch_qat(
            fp32_model,
            loaders,
            device,
            model_name=model_name,
            backend='fbgemm',
            cfg=cfg,
            checkpoint_path=qat_fbgemm_ckpt,
        )
        qat_qnnpack_ckpt = cfg.CHECKPOINT_DIR / f'{model_name}_qat_qnnpack.pt'
        qat_qnnpack_model, qat_qnnpack_conv, qat_qnnpack_hist = train_pytorch_qat(
            fp32_model,
            loaders,
            device,
            model_name=model_name,
            backend='qnnpack',
            cfg=cfg,
            checkpoint_path=qat_qnnpack_ckpt,
        )
        histories[model_name] = {
            'fp32': fp32_hist,
            'qat_fbgemm': qat_fbgemm_hist,
            'qat_qnnpack': qat_qnnpack_hist,
            'params': n_params,
        }

        qat_fbgemm_fp32_raw = cfg.ONNX_DIR / f'{model_name}_qat_fbgemm_fp32_raw.onnx'
        qat_fbgemm_fp32 = cfg.ONNX_DIR / f'{model_name}_qat_fbgemm_fp32.onnx'
        if not qat_fbgemm_fp32.exists():
            folded_qat_fbgemm = extract_folded_fp32_from_qat(qat_fbgemm_model)
            export_fp32_onnx(folded_qat_fbgemm, qat_fbgemm_fp32_raw, qat_fbgemm_fp32)
        qat_perchannel_onnx = cfg.ONNX_DIR / f'{model_name}_qat_perchannel_int8.onnx'
        quantize_onnx_static(
            qat_fbgemm_fp32, qat_perchannel_onnx, loaders['calib'], per_channel=True, reduce_range=True
        )

        qat_qnnpack_fp32_raw = cfg.ONNX_DIR / f'{model_name}_qat_qnnpack_fp32_raw.onnx'
        qat_qnnpack_fp32 = cfg.ONNX_DIR / f'{model_name}_qat_qnnpack_fp32.onnx'
        if not qat_qnnpack_fp32.exists():
            folded_qat_qnnpack = extract_folded_fp32_from_qat(qat_qnnpack_model)
            export_fp32_onnx(folded_qat_qnnpack, qat_qnnpack_fp32_raw, qat_qnnpack_fp32)
        qat_pertensor_onnx = cfg.ONNX_DIR / f'{model_name}_qat_pertensor_int8.onnx'
        quantize_onnx_static(
            qat_qnnpack_fp32, qat_pertensor_onnx, loaders['calib'], per_channel=False, reduce_range=True
        )

        variants = [
            ('FP32', fp32_onnx),
            ('PTQ INT8 (per-tensor)', ptq_pertensor_onnx),
            ('PTQ INT8 (per-channel)', ptq_perchannel_onnx),
            ('QAT INT8 (per-tensor)', qat_pertensor_onnx),
            ('QAT INT8 (per-channel)', qat_perchannel_onnx),
        ]
        graph_stats[model_name] = {}
        fp32_lat_bs1 = None
        fp32_lat_bs32 = None
        fp32_size = None
        fp32_acc = None

        for label, path in variants:
            ev = evaluate_onnx_model(path, loaders['test'], num_threads=cfg.ORT_THREADS)
            lat1 = benchmark_onnx_latency(
                path, batch_size=1, warmup=15, runs=150, num_threads=cfg.ORT_THREADS
            )
            lat32 = benchmark_onnx_latency(
                path, batch_size=32, warmup=10, runs=40, num_threads=cfg.ORT_THREADS
            )
            ginfo = inspect_onnx_graph(path)
            graph_stats[model_name][label] = ginfo

            if label == 'FP32':
                fp32_lat_bs1 = lat1['mean_ms']
                fp32_lat_bs32 = lat32['mean_ms']
                fp32_size = lat1['size_mb']
                fp32_acc = ev['top1']

            ort_summary_rows.append({
                'model': model_name,
                'variant': label,
                'top1_acc': ev['top1'],
                'delta_acc': ev['top1'] - fp32_acc,
                'top5_acc': ev['top5'],
                'size_mb': lat1['size_mb'],
                'compression_x': fp32_size / lat1['size_mb'],
                'lat_bs1_mean_ms': lat1['mean_ms'],
                'lat_bs1_median_ms': lat1['median_ms'],
                'lat_bs1_p95_ms': lat1['p95_ms'],
                'speedup_bs1_x': fp32_lat_bs1 / lat1['mean_ms'],
                'lat_bs32_mean_ms': lat32['mean_ms'],
                'throughput_bs32_ips': lat32['throughput_ips'],
                'speedup_bs32_x': fp32_lat_bs32 / lat32['mean_ms'],
                'qdq_ops': ginfo['quantize_linear_ops'],
            })
            print(
                f'  ORT {label:23s} | Top1={ev["top1"]:6.2f}% | '
                f'Size={lat1["size_mb"]:5.2f}MB | '
                f'BS1={lat1["mean_ms"]:5.2f}ms ({fp32_lat_bs1 / lat1["mean_ms"]:.2f}x) | '
                f'BS32={lat32["mean_ms"]:6.2f}ms ({fp32_lat_bs32 / lat32["mean_ms"]:.2f}x)'
            )

        pt_fp32_cpu_lat = benchmark_torch_latency(
            fp32_model, cpu, batch_size=1, warmup=10, runs=50, num_threads=cfg.ORT_THREADS
        )
        backend_rows.append({
            'model': model_name,
            'mode': 'PyTorch FP32 (CPU)',
            'backend': 'fp32',
            'eval_samples': 10000,
            'top1_acc': fp32_test_torch['top1'],
            'lat_bs1_mean_ms': pt_fp32_cpu_lat['mean_ms'],
            'lat_bs1_p95_ms': pt_fp32_cpu_lat['p95_ms'],
        })

        for backend in ('fbgemm', 'qnnpack'):
            eval_cap = 2000
            bench_runs = 60 if backend == 'fbgemm' else 30
            ptq_m = run_pytorch_ptq(fp32_model, loaders['calib'], backend=backend)
            ptq_ev = evaluate_torch_model(ptq_m, loaders['test'], cpu, max_samples=eval_cap)
            ptq_lat = benchmark_torch_latency(
                ptq_m, cpu, batch_size=1, warmup=8, runs=bench_runs, num_threads=cfg.ORT_THREADS
            )
            backend_rows.append({
                'model': model_name,
                'mode': 'PyTorch PTQ INT8',
                'backend': backend,
                'eval_samples': eval_cap,
                'top1_acc': ptq_ev['top1'],
                'lat_bs1_mean_ms': ptq_lat['mean_ms'],
                'lat_bs1_p95_ms': ptq_lat['p95_ms'],
            })

            qat_conv = qat_fbgemm_conv if backend == 'fbgemm' else qat_qnnpack_conv
            torch.backends.quantized.engine = backend
            qat_ev = evaluate_torch_model(qat_conv, loaders['test'], cpu, max_samples=eval_cap)
            qat_lat = benchmark_torch_latency(
                qat_conv, cpu, batch_size=1, warmup=8, runs=bench_runs, num_threads=cfg.ORT_THREADS
            )
            backend_rows.append({
                'model': model_name,
                'mode': 'PyTorch QAT INT8',
                'backend': backend,
                'eval_samples': eval_cap,
                'top1_acc': qat_ev['top1'],
                'lat_bs1_mean_ms': qat_lat['mean_ms'],
                'lat_bs1_p95_ms': qat_lat['p95_ms'],
            })
            print(
                f'  PyTorch {backend:7s} | PTQ={ptq_ev["top1"]:6.2f}% ({ptq_lat["mean_ms"]:.2f}ms) | '
                f'QAT={qat_ev["top1"]:6.2f}% ({qat_lat["mean_ms"]:.2f}ms)'
            )

        if device.type == 'cuda':
            for bs in (1, 32):
                gpu_fp32 = benchmark_torch_latency(
                    fp32_model, device, batch_size=bs, warmup=15, runs=100
                )
                gpu_qat_fq = benchmark_torch_latency(
                    qat_fbgemm_model, device, batch_size=bs, warmup=15, runs=100
                )
                gpu_gap_rows.append({
                    'model': model_name,
                    'batch_size': bs,
                    'gpu_fp32_ms': gpu_fp32['mean_ms'],
                    'gpu_qat_fakequant_ms': gpu_qat_fq['mean_ms'],
                    'slowdown_x': gpu_qat_fq['mean_ms'] / gpu_fp32['mean_ms'],
                })
                print(
                    f'  GPU BS={bs:2d} | FP32={gpu_fp32["mean_ms"]:.2f}ms | '
                    f'QAT fake-quant={gpu_qat_fq["mean_ms"]:.2f}ms ({gpu_qat_fq["mean_ms"] / gpu_fp32["mean_ms"]:.2f}x)'
                )

        for label, src_p in [('PTQ (FP32 weights)', fp32_onnx), ('QAT (fbgemm folded)', qat_fbgemm_fp32)]:
            for pc in (False, True):
                for rr in (False, True):
                    out_ov = cfg.ONNX_DIR / f'{model_name}_ov_{label[:3].lower()}_pc{int(pc)}_rr{int(rr)}.onnx'
                    quantize_onnx_static(
                        src_p, out_ov, loaders['calib'], per_channel=pc, reduce_range=rr
                    )
                    ov_ev = evaluate_onnx_model(
                        out_ov, loaders['test'], num_threads=cfg.ORT_THREADS, max_samples=2000
                    )
                    overflow_rows.append({
                        'model': model_name,
                        'source': label,
                        'per_channel': pc,
                        'reduce_range': rr,
                        'top1_acc': ov_ev['top1'],
                        'delta_vs_fp32': ov_ev['top1'] - fp32_acc,
                    })

        for method in ('minmax', 'entropy', 'percentile'):
            out_p = cfg.ONNX_DIR / f'{model_name}_calib_{method}.onnx'
            quantize_onnx_static(
                fp32_onnx, out_p, loaders['calib'], per_channel=True, calibrate_method=method, reduce_range=True
            )
            ev = evaluate_onnx_model(out_p, loaders['test'], num_threads=cfg.ORT_THREADS, max_samples=5000)
            calib_rows.append({
                'model': model_name,
                'calibration_method': method,
                'per_channel': True,
                'top1_acc': ev['top1'],
                'delta_acc': ev['top1'] - fp32_acc,
            })

        dist_path = cfg.TABLE_DIR / f'{model_name}_layer_distributions.csv'
        sens_path = cfg.TABLE_DIR / f'{model_name}_layer_sensitivity.csv'
        mixed_path = cfg.TABLE_DIR / f'{model_name}_mixed_precision.csv'

        print(f'  Running layer distribution and sensitivity analysis for {model_name}...')
        dist_df = analyze_layer_distributions(fp32_model, loaders['calib'], device)
        dist_df.to_csv(dist_path, index=False)

        if sens_path.exists():
            sens_df = pd.read_csv(sens_path)
        else:
            candidates = None
            if model_name == 'mobilenet_v2':
                ginfo_fp32 = inspect_onnx_graph(fp32_onnx)
                all_nodes = ginfo_fp32['conv_nodes'] + ginfo_fp32['gemm_nodes']
                risk_idx = sorted(set(
                    [0, len(all_nodes) - 1]
                    + dist_df.sort_values('w_sqnr_per_tensor_db').head(10)['layer_idx'].tolist()
                ))
                candidates = [all_nodes[i] for i in risk_idx if i < len(all_nodes)]
            sens_df = run_onnx_layer_sensitivity(
                fp32_onnx,
                loaders['calib'],
                loaders['val'],
                num_threads=cfg.ORT_THREADS,
                max_eval_samples=1000,
                per_channel=False,
                candidate_nodes=candidates,
            )
            sens_df.to_csv(sens_path, index=False)

        ranked_nodes = (
            sens_df.sort_values(['loo_recovery_gain', 'single_quant_drop'], ascending=False)['node_name']
            .tolist()
        )
        if not mixed_path.exists():
            top_k_vals = (0, 1, 2, 4, 6) if model_name == 'resnet18' else (0, 1, 2, 4, 6, 10)
            mixed_df = run_mixed_precision_ablation(
                fp32_onnx,
                loaders['calib'],
                loaders['test'],
                ranked_nodes=ranked_nodes,
                top_k_values=top_k_vals,
                per_channel=False,
                num_threads=cfg.ORT_THREADS,
                bench_runs=80,
            )
            mixed_df.to_csv(mixed_path, index=False)
        print(f'  Top sensitive node: {ranked_nodes[0]} | Mixed-precision saved.')

        pd.DataFrame(ort_summary_rows).to_csv(cfg.TABLE_DIR / 'ort_main_comparison.csv', index=False)
        pd.DataFrame(backend_rows).to_csv(cfg.TABLE_DIR / 'pytorch_backend_comparison.csv', index=False)
        pd.DataFrame(gpu_gap_rows).to_csv(cfg.TABLE_DIR / 'gpu_fakequant_gap.csv', index=False)
        pd.DataFrame(calib_rows).to_csv(cfg.TABLE_DIR / 'calibration_method_ablation.csv', index=False)
        pd.DataFrame(overflow_rows).to_csv(cfg.TABLE_DIR / 'avx2_overflow_ablation.csv', index=False)
        (cfg.RESULTS_DIR / 'training_histories.json').write_text(json.dumps(histories, indent=2))
        (cfg.RESULTS_DIR / 'graph_stats.json').write_text(json.dumps(graph_stats, indent=2))

    return {
        'environment': env_info,
        'ort_summary': ort_summary_rows,
        'backend_rows': backend_rows,
        'gpu_gap': gpu_gap_rows,
        'calib_rows': calib_rows,
        'overflow_rows': overflow_rows,
    }


if __name__ == '__main__':
    t0 = time.perf_counter()
    run_all_experiments()
    print(f'\nAll E1 experiments finished in {(time.perf_counter() - t0) / 60:.2f} minutes.')
