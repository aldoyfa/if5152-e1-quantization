# IF5152 Reproducibility Project: Quantization and Integer-Only Inference (Track E1)

Individual reproducibility study of Jacob et al. (*CVPR 2018*), *"Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference"*, evaluating FP32, static INT8 post-training quantization (PTQ), and quantization-aware training (QAT) on CIFAR-10 with ResNet-18 and MobileNetV2 deployed on CPU via ONNX Runtime.

## Track and Scope

- **Track:** E1 (Quantization & ONNX)
- **Target Paper:** B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018 (arXiv:1712.05877)
- **Models:** ResNet-18 (11.17M parameters) and MobileNetV2 (2.24M parameters), adapted for 32x32 CIFAR-10 inputs
- **Dataset:** CIFAR-10 (45,000 train / 5,000 validation / 512 stratified calibration / 10,000 test)
- **Mandatory Diagnostic:** CPU ONNX Runtime FP32 vs. PTQ vs. QAT comparison, PyTorch backend (`fbgemm` vs. `qnnpack`) and GPU non-speedup diagnostics, AVX2 `U8S8` overflow root-cause study, and per-layer quantization sensitivity with selective mixed-precision recovery.

## Hardware and Software Environment

| Component | Specification |
| :--- | :--- |
| CPU | AMD Ryzen 5 5600H (6 cores / 12 threads, x86_64, AVX2, no AVX-512 VNNI) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, 3,792 MiB usable) |
| OS | Linux 7.3.7-2-cachyos (x86_64) |
| Python | 3.11.18 |
| PyTorch / Torchvision | 2.15.0+cu132 / 0.29.2+cu132 (CUDA 13.2) |
| ONNX / ONNX Runtime | 1.23.2 / 1.32.0 (`CPUExecutionProvider`) |

## Repository Structure

```text
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── e1_quantization_onnx.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── models.py
│   ├── quantization.py
│   ├── onnx_utils.py
│   ├── sensitivity.py
│   └── run_experiments.py
├── results/
│   ├── environment.json
│   ├── graph_stats.json
│   ├── training_histories.json
│   ├── figures/
│   ├── tables/
│   └── logs/
└── report.md
```

Datasets (`data/`), model checkpoints (`checkpoints/`, `*.pt`), and exported `.onnx` binaries (`onnx_models/`, `*.onnx`) are excluded via `.gitignore`.

## Reproduction Commands

1. Create a virtual environment and install pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the full experiment pipeline (trains FP32 and QAT models with seed `42`, exports ONNX FP32/PTQ/QAT graphs, benchmarks CPU/GPU latency, and computes layer sensitivity tables):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.run_experiments
```

To run a shorter smoke check with fewer epochs:

```bash
E1_FP32_EPOCHS=5 E1_QAT_EPOCHS=2 python -m src.run_experiments
```

3. Execute the analysis notebook end-to-end and regenerate all figures in `results/figures/`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/e1_quantization_onnx.ipynb
```

## Key Results Summary (ONNX Runtime CPU, Ryzen 5 5600H, 4 Threads)

| Model | Variant | Test Top-1 (%) | ONNX Size (MB) | Compression | BS=1 Latency (ms) | BS=32 Latency (ms) | BS=32 Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | FP32 | 94.26 | 42.62 | 1.00x | 3.51 | 88.15 | 1.00x |
| ResNet-18 | PTQ INT8 (per-tensor) | 94.17 | 10.71 | 3.98x | 1.59 | 43.85 | 2.01x |
| ResNet-18 | PTQ INT8 (per-channel) | 94.14 | 10.77 | 3.96x | 1.69 | 44.29 | 1.99x |
| ResNet-18 | QAT INT8 (per-tensor) | 94.12 | 10.71 | 3.98x | 1.69 | 45.43 | 1.94x |
| ResNet-18 | QAT INT8 (per-channel) | 94.27 | 10.77 | 3.96x | 1.73 | 44.98 | 1.96x |
| MobileNetV2 | FP32 | 91.41 | 8.50 | 1.00x | 1.94 | 112.83 | 1.00x |
| MobileNetV2 | PTQ INT8 (per-tensor) | 91.12 | 2.27 | 3.74x | 1.21 | 35.49 | 3.18x |
| MobileNetV2 | PTQ INT8 (per-channel) | 91.21 | 2.49 | 3.42x | 1.33 | 34.04 | 3.31x |
| MobileNetV2 | QAT INT8 (per-tensor) | 89.92 | 2.29 | 3.71x | 1.36 | 37.68 | 2.99x |
| MobileNetV2 | QAT INT8 (per-channel) | 86.74 | 2.50 | 3.40x | 1.24 | 33.82 | 3.34x |

Full analysis, hardware root causes (AVX2 `U8S8` saturation without VNNI, `fbgemm` vs. `qnnpack` latency gap, QAT VRAM OOM on 4 GB GPU, and direct QAT ONNX export failure), and layer sensitivity diagnostics are documented in [report.md](report.md) and [notebooks/e1_quantization_onnx.ipynb](notebooks/e1_quantization_onnx.ipynb).
