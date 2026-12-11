import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .onnx_utils import (
    benchmark_onnx_latency,
    evaluate_onnx_model,
    inspect_onnx_graph,
    quantize_onnx_static,
)


def _fake_quant_tensor(x: torch.Tensor, bits: int = 8, symmetric: bool = False) -> torch.Tensor:
    qmin = -(2 ** (bits - 1) - 1) if symmetric else 0
    qmax = (2 ** (bits - 1) - 1) if symmetric else (2 ** bits - 1)
    if symmetric:
        max_abs = x.abs().max().clamp(min=1e-8)
        scale = max_abs / qmax
        q = torch.clamp(torch.round(x / scale), qmin, qmax)
        return q * scale
    xmin = x.min()
    xmax = x.max()
    scale = (xmax - xmin).clamp(min=1e-8) / (qmax - qmin)
    zp = torch.round(-xmin / scale).clamp(qmin, qmax)
    q = torch.clamp(torch.round(x / scale) + zp, qmin, qmax)
    return (q - zp) * scale


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    signal = torch.mean(ref.float() ** 2).item()
    noise = torch.mean((ref.float() - approx.float()) ** 2).item()
    if noise <= 1e-12:
        return 60.0
    return float(10.0 * np.log10(max(signal, 1e-12) / noise))


@torch.no_grad()
def analyze_layer_distributions(
    model: nn.Module,
    calib_loader,
    device: torch.device,
) -> pd.DataFrame:
    model = model.to(device).eval()
    act_records: dict[str, list[torch.Tensor]] = {}
    hooks = []

    target_layers: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            target_layers.append((name, module))
            act_records[name] = []

            def make_hook(layer_name):
                def hook(_mod, _inp, out):
                    act_records[layer_name].append(out.detach().cpu())
                return hook

            hooks.append(module.register_forward_hook(make_hook(name)))

    for idx, (images, _) in enumerate(calib_loader):
        model(images.to(device))
        if idx >= 1:
            break

    for h in hooks:
        h.remove()

    rows = []
    for order, (name, module) in enumerate(target_layers):
        w = module.weight.detach().cpu().float()
        w_flat = w.reshape(-1)
        w_std = float(w_flat.std().item())
        w_kurt = float((((w_flat - w_flat.mean()) / max(w_std, 1e-8)) ** 4).mean().item())
        w_range = float((w.max() - w.min()).item())

        w_per_ch = w.reshape(w.shape[0], -1)
        ch_ranges = (w_per_ch.max(dim=1).values - w_per_ch.min(dim=1).values).clamp(min=1e-8)
        ch_range_ratio = float((ch_ranges.max() / ch_ranges.median()).item())

        w_q_tensor = _fake_quant_tensor(w, bits=8, symmetric=True)
        w_sqnr_tensor = _sqnr_db(w, w_q_tensor)

        acts = torch.cat(act_records[name], dim=0).float()
        a_flat = acts.reshape(-1)
        a_min = float(a_flat.min().item())
        a_max = float(a_flat.max().item())
        if a_flat.numel() > 200_000:
            step = a_flat.numel() // 200_000
            a_sample = a_flat[::step]
        else:
            a_sample = a_flat
        a_p999 = float(torch.quantile(a_sample, 0.999).item())
        a_range = a_max - a_min
        a_q = _fake_quant_tensor(acts, bits=8, symmetric=False)
        a_sqnr = _sqnr_db(acts, a_q)
        a_cos = float(
            F.cosine_similarity(
                acts.double().reshape(1, -1), a_q.double().reshape(1, -1)
            ).item()
        )

        if isinstance(module, nn.Conv2d):
            if module.groups == module.in_channels and module.groups > 1:
                layer_type = 'depthwise_conv'
            elif module.kernel_size == (1, 1):
                layer_type = 'pointwise_conv'
            else:
                layer_type = 'standard_conv'
        else:
            layer_type = 'linear'

        rows.append({
            'layer_idx': order,
            'layer_name': name,
            'layer_type': layer_type,
            'params': int(w.numel()),
            'w_range': w_range,
            'w_kurtosis': w_kurt,
            'w_ch_range_ratio': ch_range_ratio,
            'w_sqnr_per_tensor_db': w_sqnr_tensor,
            'a_min': a_min,
            'a_max': a_max,
            'a_p999': a_p999,
            'a_range': a_range,
            'a_sqnr_db': a_sqnr,
            'a_cosine_sim': a_cos,
        })

    return pd.DataFrame(rows)


def run_onnx_layer_sensitivity(
    fp32_onnx_path: Path,
    calib_loader,
    eval_loader,
    num_threads: int = 4,
    max_eval_samples: int = 2000,
    per_channel: bool = False,
    candidate_nodes: list[str] | None = None,
) -> pd.DataFrame:
    info = inspect_onnx_graph(fp32_onnx_path)
    quantizable_nodes = info['conv_nodes'] + info['gemm_nodes']
    target_nodes = candidate_nodes if candidate_nodes is not None else quantizable_nodes

    fp32_acc = evaluate_onnx_model(
        fp32_onnx_path, eval_loader, num_threads=num_threads, max_samples=max_eval_samples
    )['top1']

    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        full_ptq_path = tmp / 'full_ptq.onnx'
        quantize_onnx_static(
            fp32_onnx_path,
            full_ptq_path,
            calib_loader,
            nodes_to_exclude=[],
            per_channel=per_channel,
        )
        full_ptq_acc = evaluate_onnx_model(
            full_ptq_path, eval_loader, num_threads=num_threads, max_samples=max_eval_samples
        )['top1']

        for idx, node_name in enumerate(target_nodes):
            only_this_exclude = [n for n in quantizable_nodes if n != node_name]
            single_path = tmp / f'single_{idx}.onnx'
            quantize_onnx_static(
                fp32_onnx_path,
                single_path,
                calib_loader,
                nodes_to_exclude=only_this_exclude,
                per_channel=per_channel,
            )
            single_acc = evaluate_onnx_model(
                single_path, eval_loader, num_threads=num_threads, max_samples=max_eval_samples
            )['top1']

            loo_path = tmp / f'loo_{idx}.onnx'
            quantize_onnx_static(
                fp32_onnx_path,
                loo_path,
                calib_loader,
                nodes_to_exclude=[node_name],
                per_channel=per_channel,
            )
            loo_acc = evaluate_onnx_model(
                loo_path, eval_loader, num_threads=num_threads, max_samples=max_eval_samples
            )['top1']

            rows.append({
                'node_idx': quantizable_nodes.index(node_name),
                'node_name': node_name,
                'fp32_top1': fp32_acc,
                'full_ptq_top1': full_ptq_acc,
                'single_quant_top1': single_acc,
                'single_quant_drop': fp32_acc - single_acc,
                'loo_exclude_top1': loo_acc,
                'loo_recovery_gain': loo_acc - full_ptq_acc,
            })

    return pd.DataFrame(rows)


def run_mixed_precision_ablation(
    fp32_onnx_path: Path,
    calib_loader,
    test_loader,
    ranked_nodes: list[str],
    top_k_values: tuple[int, ...] = (0, 1, 2, 4, 6),
    per_channel: bool = False,
    num_threads: int = 4,
    bench_runs: int = 120,
) -> pd.DataFrame:
    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for k in top_k_values:
            excluded = ranked_nodes[:k]
            out_path = tmp / f'mixed_k{k}.onnx'
            quantize_onnx_static(
                fp32_onnx_path,
                out_path,
                calib_loader,
                nodes_to_exclude=excluded,
                per_channel=per_channel,
            )
            ev = evaluate_onnx_model(out_path, test_loader, num_threads=num_threads)
            lat = benchmark_onnx_latency(
                out_path, batch_size=1, warmup=15, runs=bench_runs, num_threads=num_threads
            )
            rows.append({
                'excluded_fp32_layers': k,
                'excluded_names': ', '.join(excluded) if excluded else 'none',
                'test_top1': ev['top1'],
                'test_top5': ev['top5'],
                'size_mb': lat['size_mb'],
                'cpu_latency_bs1_ms': lat['mean_ms'],
                'cpu_p95_bs1_ms': lat['p95_ms'],
            })
    return pd.DataFrame(rows)
