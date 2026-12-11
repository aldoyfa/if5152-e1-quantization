import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch


class Settings:
    SEED = 42
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR = PROJECT_ROOT / 'data'
    CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'
    ONNX_DIR = PROJECT_ROOT / 'onnx_models'
    RESULTS_DIR = PROJECT_ROOT / 'results'
    FIG_DIR = RESULTS_DIR / 'figures'
    TABLE_DIR = RESULTS_DIR / 'tables'
    LOG_DIR = RESULTS_DIR / 'logs'

    NUM_CLASSES = 10
    VAL_SIZE = 5000
    CALIB_SAMPLES = 512
    BATCH_SIZE = 128
    EVAL_BATCH_SIZE = 256
    NUM_WORKERS = 4

    FP32_EPOCHS = int(os.environ.get('E1_FP32_EPOCHS', '50'))
    QAT_EPOCHS = int(os.environ.get('E1_QAT_EPOCHS', '12'))
    MODEL_HPARAMS = {
        'resnet18': {'fp32_lr': 0.1, 'wd': 5e-4, 'qat_lr': 1e-3, 'qat_epochs': 12, 'qat_micro_batch': 128},
        'mobilenet_v2': {'fp32_lr': 0.05, 'wd': 4e-5, 'qat_lr': 1e-3, 'qat_epochs': 6, 'qat_micro_batch': 32},
    }
    MOMENTUM = 0.9

    BENCH_WARMUP = 20
    BENCH_RUNS_BS1 = 200
    BENCH_RUNS_BS32 = 60
    ORT_THREADS = int(os.environ.get('E1_ORT_THREADS', '4'))

    MODELS = ('resnet18', 'mobilenet_v2')


def ensure_dirs(cfg: Settings = Settings) -> None:
    for directory in (
        cfg.DATA_DIR,
        cfg.CHECKPOINT_DIR,
        cfg.ONNX_DIR,
        cfg.RESULTS_DIR,
        cfg.FIG_DIR,
        cfg.TABLE_DIR,
        cfg.LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = Settings.SEED) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_environment_info() -> dict:
    import onnx
    import onnxruntime as ort
    import torchvision

    info = {
        'python': sys.version.split()[0],
        'os': f'{platform.system()} {platform.release()} ({platform.machine()})',
        'cpu_count': os.cpu_count(),
        'pytorch': torch.__version__,
        'torchvision': torchvision.__version__,
        'cuda_version': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None',
        'gpu_vram_mb': (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2))
            if torch.cuda.is_available()
            else 0
        ),
        'onnx': onnx.__version__,
        'onnxruntime': ort.__version__,
        'ort_providers': ort.get_available_providers(),
        'pytorch_qengines': list(torch.backends.quantized.supported_engines),
    }
    return info
