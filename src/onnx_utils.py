import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)


class LoaderCalibrationReader(CalibrationDataReader):
    def __init__(self, loader, input_name: str = 'input'):
        self.input_name = input_name
        self._batches = [images.numpy().astype(np.float32) for images, _ in loader]
        self._iter = iter(self._batches)

    def get_next(self):
        batch = next(self._iter, None)
        if batch is None:
            return None
        return {self.input_name: batch}

    def rewind(self):
        self._iter = iter(self._batches)


def export_fp32_onnx(
    model: torch.nn.Module,
    raw_path: Path,
    prep_path: Path,
    opset: int = 17,
) -> Path:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    prep_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to('cpu').eval()
    dummy = torch.randn(1, 3, 32, 32, dtype=torch.float32)

    export_kwargs = dict(
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(cpu_model, dummy, str(raw_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(cpu_model, dummy, str(raw_path), **export_kwargs)

    onnx.checker.check_model(str(raw_path))
    quant_pre_process(str(raw_path), str(prep_path), skip_symbolic_shape=False)
    onnx.checker.check_model(str(prep_path))
    return prep_path


def inspect_onnx_graph(onnx_path: Path) -> dict:
    model = onnx.load(str(onnx_path))
    op_counts: dict[str, int] = {}
    conv_nodes = []
    gemm_nodes = []
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type == 'Conv':
            conv_nodes.append(node.name)
        elif node.op_type in ('Gemm', 'MatMul'):
            gemm_nodes.append(node.name)

    return {
        'size_mb': onnx_path.stat().st_size / (1024 ** 2),
        'total_nodes': len(model.graph.node),
        'op_counts': op_counts,
        'quantize_linear_ops': op_counts.get('QuantizeLinear', 0),
        'dequantize_linear_ops': op_counts.get('DequantizeLinear', 0),
        'conv_nodes': conv_nodes,
        'gemm_nodes': gemm_nodes,
    }


def quantize_onnx_static(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    calib_loader,
    nodes_to_exclude: list[str] | None = None,
    per_channel: bool = True,
    calibrate_method: str = 'minmax',
    reduce_range: bool = True,
) -> Path:
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    reader = LoaderCalibrationReader(calib_loader, input_name='input')
    method_map = {
        'minmax': CalibrationMethod.MinMax,
        'entropy': CalibrationMethod.Entropy,
        'percentile': CalibrationMethod.Percentile,
    }
    quantize_static(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=reduce_range,
        calibrate_method=method_map[calibrate_method],
        nodes_to_exclude=nodes_to_exclude or [],
    )
    onnx.checker.check_model(str(int8_onnx_path))
    return int8_onnx_path


def make_ort_session(
    onnx_path: Path,
    providers: list[str] | None = None,
    num_threads: int = 4,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=providers or ['CPUExecutionProvider'],
    )


def evaluate_onnx_model(
    onnx_path: Path,
    loader,
    providers: list[str] | None = None,
    num_threads: int = 4,
    max_samples: int | None = None,
) -> dict:
    session = make_ort_session(onnx_path, providers=providers, num_threads=num_threads)
    input_name = session.get_inputs()[0].name

    correct_top1 = 0
    correct_top5 = 0
    total = 0
    per_class_correct = np.zeros(10, dtype=np.int64)
    per_class_total = np.zeros(10, dtype=np.int64)

    for images, targets in loader:
        arr = images.numpy().astype(np.float32)
        y = targets.numpy()
        if max_samples is not None and total + len(y) > max_samples:
            keep = max_samples - total
            arr = arr[:keep]
            y = y[:keep]

        logits = session.run(None, {input_name: arr})[0]
        preds = np.argmax(logits, axis=1)
        correct_top1 += int((preds == y).sum())

        top5 = np.argsort(logits, axis=1)[:, -5:]
        correct_top5 += int(np.any(top5 == y[:, None], axis=1).sum())

        for cls in range(10):
            mask = y == cls
            per_class_total[cls] += int(mask.sum())
            per_class_correct[cls] += int((preds[mask] == cls).sum())

        total += len(y)
        if max_samples is not None and total >= max_samples:
            break

    per_class_acc = (100.0 * per_class_correct / np.maximum(per_class_total, 1)).tolist()
    return {
        'top1': 100.0 * correct_top1 / total,
        'top5': 100.0 * correct_top5 / total,
        'samples': total,
        'per_class_acc': per_class_acc,
    }


def benchmark_onnx_latency(
    onnx_path: Path,
    batch_size: int = 1,
    warmup: int = 20,
    runs: int = 200,
    providers: list[str] | None = None,
    num_threads: int = 4,
) -> dict:
    session = make_ort_session(onnx_path, providers=providers, num_threads=num_threads)
    input_name = session.get_inputs()[0].name
    rng = np.random.default_rng(42)
    sample = rng.standard_normal((batch_size, 3, 32, 32)).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {input_name: sample})

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: sample})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    return {
        'batch_size': batch_size,
        'mean_ms': float(arr.mean()),
        'median_ms': float(np.median(arr)),
        'p95_ms': float(np.percentile(arr, 95)),
        'std_ms': float(arr.std()),
        'throughput_ips': float(batch_size * 1000.0 / arr.mean()),
        'size_mb': onnx_path.stat().st_size / (1024 ** 2),
    }


@torch.no_grad()
def benchmark_torch_latency(
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 1,
    warmup: int = 20,
    runs: int = 200,
    num_threads: int = 4,
) -> dict:
    if device.type == 'cpu':
        torch.set_num_threads(num_threads)

    model = model.to(device).eval()
    sample = torch.randn(batch_size, 3, 32, 32, device=device)

    for _ in range(warmup):
        model(sample)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    times_ms = []
    for _ in range(runs):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        model(sample)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    return {
        'batch_size': batch_size,
        'mean_ms': float(arr.mean()),
        'median_ms': float(np.median(arr)),
        'p95_ms': float(np.percentile(arr, 95)),
        'std_ms': float(arr.std()),
        'throughput_ips': float(batch_size * 1000.0 / arr.mean()),
    }
