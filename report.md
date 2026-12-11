# IF5152 Reproducibility & Failure-Analysis Report: Quantization and Integer-Only Inference (Track E1)

**Target Paper:** B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko, *"Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference,"* CVPR 2018 (arXiv:1712.05877).  
**Scope:** Replicating FP32 vs. INT8 Post-Training Quantization (PTQ) vs. INT8 Quantization-Aware Training (QAT) on CIFAR-10 using ResNet-18 and MobileNetV2, exported to ONNX Runtime for CPU benchmarking, with hardware/backend gap diagnosis and per-layer sensitivity analysis.

---

## 1. Paper Claim Summary

Jacob et al. (2018) introduce an affine quantization scheme mapping real values $r$ to 8-bit integers $q$ via $r = S(q - Z)$ with 8-bit weights and activations, 32-bit integer biases ($S_{\text{bias}} = S_w S_a$), and integer-only multiply-accumulate inference. During Quantization-Aware Training (QAT), batch normalization (BN) parameters are folded into convolution weights ($w_{\text{fold}} = \gamma w / \sqrt{\text{EMA}(\sigma_B^2) + \varepsilon}$, Section 3.2, Eq. 14) and fake-quantization simulates rounding in the forward pass while gradients pass via a straight-through estimator. To prevent 16-bit intermediate accumulator overflow on ARM NEON (Appendix B), 8-bit weights are clamped to $[-127, 127]$.

| Target Claim in Jacob et al. (2018) | Dataset / Hardware | FP32 Metric | INT8 QAT Metric | Delta |
| :--- | :--- | :---: | :---: | :---: |
| Table 4.1: ResNet-50 | ImageNet / TF + `gemmlowp` | 76.4% Top-1 | 74.9% Top-1 | -1.5% |
| Table 4.1: ResNet-100 | ImageNet / TF + `gemmlowp` | 78.0% Top-1 | 76.6% Top-1 | -1.4% |
| Table 4.1: ResNet-150 | ImageNet / TF + `gemmlowp` | 78.8% Top-1 | 76.7% Top-1 | -2.1% |
| Table 4.3: Inception v3 (`ReLU6` vs. `ReLU`) | ImageNet / TF + `gemmlowp` | 78.4% / 78.3% | 75.4% / 74.2% | -3.0% / -4.1% |
| Section 4.2.1 & Table 4.4: MobileNet / SSD | ImageNet & COCO / Snapdragon 835 | 22.1 mAP | 21.7 mAP (~2x faster) | -0.4 mAP |

**Original training protocol (Appendix D):** ResNets were trained on ImageNet (224x224) using TensorFlow (`tf.contrib.quantize`) with 50 asynchronous workers, batch size 32, momentum 0.9, staircase learning-rate decay from $10^{-5}$, and activation quantization delayed for 500,000 steps (~100 epochs). Inference latency was measured single-threaded on Qualcomm Snapdragon 835 big/LITTLE and Snapdragon 821 cores comparing `gemmlowp` (INT8 GEMM) against `Eigen` (FP32 GEMM).

---

## 2. Environment and Implementation Gap Analysis

### 2.1 Local Hardware and Software Stack

| Component | Observed Local Environment | Paper Environment |
| :--- | :--- | :--- |
| Training Accelerator | 1x NVIDIA RTX 3050 Laptop GPU (3,792 MiB usable VRAM) | 50 asynchronous TensorFlow workers |
| CPU Benchmarking Target | AMD Ryzen 5 5600H (x86_64, 6C/12T, `avx2`, no `avx512_vnni`) | Qualcomm Snapdragon 835 / 821 (ARM NEON) |
| Framework & Export | PyTorch 2.15.0+cu132, Torchvision 0.29.2, ONNX 1.23.2, ONNX Runtime 1.32.0 | TensorFlow 1.x (`tf.contrib.quantize`), `gemmlowp`, `Eigen` |
| ORT Execution Providers | `CPUExecutionProvider`, `AzureExecutionProvider` (no TensorRT EP) | Custom ARM C++ binary (`adb` + `taskset`) |
| Dataset & Input Resolution | CIFAR-10 (45k train / 5k val / 512 calib / 10k test, 32x32) | ImageNet (1.28M train, 224x224) and COCO (320x320) |

### 2.2 Concrete Implementation and Hardware Gaps Discovered

1. **QAT VRAM Expansion and 4 GB OOM on MobileNetV2:** Under FP32 mixed precision (AMP) at batch size 128, ResNet-18 used 453 MiB VRAM and MobileNetV2 used 2,329 MiB (because 32x32 stride-1 early blocks keep 6x inverted-residual expansion feature maps at full spatial resolution). Enabling PyTorch QAT disables AMP and inserts `ConvBnReLU2d._forward_approximate`, which allocates an additional FP32 intermediate tensor (`conv_orig = conv / scale_factor`). ResNet-18 VRAM jumped 3.14x to 1,423 MiB, and MobileNetV2 crashed with `torch.OutOfMemoryError` (`Tried to allocate 96.00 MiB. GPU 0 has a total capacity of 3.70 GiB of which 110.94 MiB is free`, saved in `results/logs/oom_mobilenet_qat_bs128.log`). Splitting each batch into micro-batches of 32 with 4-step gradient accumulation kept the exact effective batch size of 128 while capping MobileNetV2 QAT peak VRAM at 2,270 MiB.

![FP32 baseline convergence, QAT trajectory, and training VRAM profile](results/figures/02_training_curves_vram.png)

2. **Direct QAT-to-ONNX Export Blocker and PyTorch API Deprecation:** PyTorch 2.15.0 emits deprecation warnings for `torch.ao.quantization` eager mode in favor of `torchao`. Moreover, calling `torch.onnx.export` directly on a `prepare_qat` model fails immediately with `UnsupportedOperatorError: Exporting the operator 'aten::fused_moving_avg_obs_fake_quant' to ONNX opset version 17 is not supported`. We resolved this by folding trained BN parameters into standard FP32 convolution weights (`extract_folded_fp32_from_qat`), verified against the trained QAT checkpoints (fake-quant disabled) to $9.54 \times 10^{-7}$ max absolute error on ResNet-18 and $2.15 \times 10^{-6}$ on MobileNetV2, before exporting to ONNX and lowering to QDQ INT8 via ONNX Runtime.
3. **AVX2 `U8S8` Accumulator Saturation Without VNNI:** `lscpu` confirms the Ryzen 5 5600H exposes `avx2` without `avx512_vnni`. Without VNNI, ONNX Runtime's x86 `U8S8` multiply-add (`vpmaddubsw`) accumulates pairs of `uint8 * int8` products inside 16-bit signed lanes, where $255 \times 127 \times 2 = 64{,}770 > 32{,}767$ overflows. Under default `reduce_range=False`, per-channel INT8 PTQ dropped 3.00 percentage points on MobileNetV2 and per-channel folded QAT collapsed to 27.70% (detailed in Section 3.3). Setting `reduce_range=True` constrains weights to 7 bits ($[-64, 63]$) and eliminates saturation, mirroring Jacob et al.'s Appendix B overflow mitigation on ARM NEON.
4. **Fused vs. Unfused Observer Mismatch on MobileNetV2 QAT Export:** Native PyTorch `fbgemm` QAT folds and quantizes `Conv+BN+ReLU` outputs post-ReLU ($[0, \max]$), achieving 90.99% full-test Top-1 on MobileNetV2. When folded weights are re-quantized through ONNX `quant_pre_process`, ONNX quantizes the pre-ReLU convolution output tensor separately across 52 conv layers, explaining why MobileNetV2 folded QAT drops to 86.74% (per-channel) and 89.92% (per-tensor) in ONNX Runtime despite intact FP32 folded accuracy (91.22%).

---

## 3. Replication Results and Root-Cause Analysis

### 3.1 Paper Reported vs. Local Scaled Replication

Full ImageNet replication (1.28M images at 224x224, 100 epochs across 50 asynchronous workers) is infeasible on a single 4 GB laptop GPU: ResNet-18 on CIFAR-10 (45k images at 32x32, 50 epochs) took 22.6 minutes (27.1 s/epoch), and extrapolating 28.5x more samples with ResNet-50's ~7.3x higher FLOPs at 224x224 yields >1.5 hours per epoch (>150 hours for 100 epochs) before accounting for 224x224 QAT VRAM overflow. Below we compare Jacob et al.'s ImageNet/COCO deltas against our scaled CIFAR-10 replication on ONNX Runtime CPU:

| Family | Paper Benchmark (Jacob et al., 2018) | Paper FP32 -> INT8 Delta | Local Scaled Benchmark (CIFAR-10, ORT CPU) | Local FP32 -> INT8 Delta | Compression / CPU Speedup |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **ResNet** | ResNet-50 (ImageNet, Table 4.1) | 76.4% -> 74.9% (-1.50%) | ResNet-18 (CIFAR-10, QAT per-channel) | 94.26% -> 94.27% (+0.01%) | 3.96x size / 2.03x BS=1 |
| **ResNet** | ResNet-50 (ImageNet, Table 4.1) | 76.4% -> 74.9% (-1.50%) | ResNet-18 (CIFAR-10, PTQ per-tensor) | 94.26% -> 94.17% (-0.09%) | 3.98x size / 2.21x BS=1 |
| **MobileNet** | MobileNet SSD (COCO, Table 4.4) | 22.1 -> 21.7 mAP (~2x faster) | MobileNetV2 (CIFAR-10, PTQ per-channel) | 91.41% -> 91.21% (-0.20%) | 3.42x size / 3.31x BS=32 |
| **MobileNet** | MobileNet (ImageNet, Sec. 4.2.1) | ~1-2% gap on ARM NEON | MobileNetV2 (CIFAR-10, PyTorch `fbgemm` QAT) | 91.40% -> 90.99% (-0.41%) | 2.65x faster vs. PyTorch FP32 |

### 3.2 Full ONNX Runtime CPU Comparison (10,000-Image CIFAR-10 Test Set)

All ONNX Runtime benchmarks were executed on AMD Ryzen 5 5600H with `CPUExecutionProvider` (4 intra-op threads, 1 inter-op thread, `ORT_ENABLE_ALL`, `reduce_range=True`, fixed seed `42`).

| Model | Variant | Test Top-1 (%) | Delta vs. FP32 | ONNX Size (MB) | Compression | BS=1 Mean (ms) | BS=1 Speedup | BS=32 Mean (ms) | BS=32 Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | FP32 | 94.26 | 0.00 | 42.62 | 1.00x | 3.51 | 1.00x | 88.15 | 1.00x |
| ResNet-18 | PTQ INT8 (per-tensor) | 94.17 | -0.09 | 10.71 | 3.98x | 1.59 | 2.21x | 43.85 | 2.01x |
| ResNet-18 | PTQ INT8 (per-channel) | 94.14 | -0.12 | 10.77 | 3.96x | 1.69 | 2.08x | 44.29 | 1.99x |
| ResNet-18 | QAT INT8 (per-tensor) | 94.12 | -0.14 | 10.71 | 3.98x | 1.69 | 2.07x | 45.43 | 1.94x |
| ResNet-18 | QAT INT8 (per-channel) | **94.27** | **+0.01** | 10.77 | 3.96x | 1.73 | 2.03x | 44.98 | 1.96x |
| **MobileNetV2** | FP32 | 91.41 | 0.00 | 8.50 | 1.00x | 1.94 | 1.00x | 112.83 | 1.00x |
| MobileNetV2 | PTQ INT8 (per-tensor) | 91.12 | -0.29 | 2.27 | 3.74x | 1.21 | 1.60x | 35.49 | 3.18x |
| MobileNetV2 | PTQ INT8 (per-channel) | **91.21** | **-0.20** | 2.49 | 3.42x | 1.33 | 1.45x | 34.04 | 3.31x |
| MobileNetV2 | QAT INT8 (per-tensor) | 89.92 | -1.49 | 2.29 | 3.71x | 1.36 | 1.43x | 37.68 | 2.99x |
| MobileNetV2 | QAT INT8 (per-channel) | 86.74 | -4.67 | 2.50 | 3.40x | 1.24 | 1.56x | 33.82 | 3.34x |

![ONNX Runtime CPU accuracy, BS=1 latency, and BS=32 latency](results/figures/03_ort_accuracy_latency_size.png)

**Comparison with Jacob et al. (2018):** ResNet-18 closely matches and improves upon the paper's ResNet-50 accuracy margin (-1.5% on ImageNet vs. -0.14% to +0.01% on CIFAR-10) while reproducing the expected ~4x storage reduction (3.96x-3.98x) and ~2x CPU speedup (2.0x-2.2x). MobileNetV2 achieves 3.40x-3.74x compression and up to 3.34x batched CPU speedup (946 images/s vs. 284 images/s in FP32) with only -0.20% accuracy loss under static per-channel PTQ.

### 3.3 PyTorch CPU Backends (`fbgemm` vs. `qnnpack`) and GPU Non-Speedup Proof

| Model | Runtime / Backend | Eval Samples | Top-1 (%) | BS=1 Latency (ms) | Relative Speed vs. PyTorch FP32 CPU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ResNet-18 | PyTorch FP32 (CPU) | 10,000 | 94.26 | 10.91 | 1.00x |
| ResNet-18 | PyTorch QAT INT8 (`fbgemm`, x86) | 2,000 | 94.45 | 2.59 | 4.21x faster |
| ResNet-18 | PyTorch QAT INT8 (`qnnpack`, ARM) | 2,000 | 94.50 | 23.67 | **2.17x slower** |
| ResNet-18 | ONNX Runtime PTQ INT8 (CPU) | 10,000 | 94.17 | **1.59** | **6.86x faster** |
| MobileNetV2 | PyTorch FP32 (CPU) | 10,000 | 91.40 | 8.93 | 1.00x |
| MobileNetV2 | PyTorch QAT INT8 (`fbgemm`, x86) | 2,000 | 91.75 | 3.37 | 2.65x faster |
| MobileNetV2 | PyTorch QAT INT8 (`qnnpack`, ARM) | 2,000 | 92.20 | 17.32 | **1.94x slower** |
| MobileNetV2 | ONNX Runtime PTQ INT8 (CPU) | 10,000 | 91.12 | **1.21** | **7.38x faster** |

On x86_64, `qnnpack` falls back to scalar paths because ARM NEON intrinsics are absent, making it 9.1x slower than `fbgemm` on ResNet-18 and 5.1x slower on MobileNetV2 despite preserving accuracy. Meanwhile, GPU benchmarking on the RTX 3050 confirms that INT8 speedups do not appear without TensorRT INT8 calibration:

| Model | Batch Size | PyTorch FP32 GPU (ms) | PyTorch QAT Fake-Quant GPU (ms) | QAT Slowdown on GPU |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-18 | 1 | 2.04 | 8.81 | **4.33x slower** |
| ResNet-18 | 32 | 9.10 | 17.90 | **1.97x slower** |
| MobileNetV2 | 1 | 3.45 | 19.16 | **5.56x slower** |
| MobileNetV2 | 32 | 23.25 | 52.31 | **2.25x slower** |

At BS=1 on 32x32 inputs, CPU ONNX Runtime INT8 (1.59 ms ResNet-18, 1.21 ms MobileNetV2) is actually faster than FP32 on the RTX 3050 GPU (2.04 ms and 3.45 ms) because single-sample CUDA launch overhead dominates.

![PyTorch backend latency and GPU fake-quant slowdown](results/figures/04_backend_and_gpu_gap.png)

### 3.4 AVX2 Overflow Ablation (`reduce_range=False` vs. `reduce_range=True`)

| Model | Weight Source | Per-Channel | `reduce_range=False` Top-1 (%) | `reduce_range=True` Top-1 (%) | Recovery Gain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ResNet-18 | PTQ (FP32 weights) | True | 93.80 | 94.45 | +0.65% |
| ResNet-18 | QAT (`fbgemm` folded) | True | 93.95 | 94.60 | +0.65% |
| MobileNetV2 | PTQ (FP32 weights) | True | 88.85 | 91.85 | **+3.00%** |
| MobileNetV2 | QAT (`fbgemm` folded) | True | **27.70** | 86.95 | **+59.25%** |

*(Evaluated on the first 2,000 test samples across all 16 combinations in `results/tables/avx2_overflow_ablation.csv`.)*

![AVX2 U8S8 overflow ablation](results/figures/05_avx2_overflow_ablation.png)

---

## 4. Diagnostic and Ablation Study: Quantization-Sensitive Layers

### 4.1 Weight Kurtosis, Cross-Channel Range Variance, and Per-Layer SQNR

To test Jacob et al.'s diagnosis (Section 3) that cross-channel range disparity and outlier weights drive quantization loss, we profiled every Conv2d and Linear layer across ResNet-18 (21 layers) and MobileNetV2 (53 layers):

- **ResNet-18:** `conv1` has the highest cross-channel weight range ratio (**6.96x**) and wide unbounded activation span (`[-6.30, 6.44]`, `p99.9 = 2.39`, activation SQNR **28.72 dB**). Early residual blocks `layer1.0.conv1` and `layer1.1.conv1` exhibit heavy-tailed weights (kurtosis **31.63** and **27.94**, cross-channel ratio **6.47x**), dropping weight per-tensor SQNR to **25.93 dB** and activation SQNR to **27.73 dB**.
- **MobileNetV2:** Grouping all 53 layers by operator type shows that **depthwise convolutions** (17 layers) have the lowest median activation SQNR (**24.61 dB**, min **16.00 dB**) compared to pointwise convolutions (34 layers, median **28.98 dB**), stem conv (**38.51 dB**), and the linear classifier (**44.64 dB**). The early depthwise layer `features.1.conv.0.0` reaches weight kurtosis **9.02** and cross-channel ratio **4.44x** (highest in MobileNetV2), while late expansion layers `features.17.conv.0.0` and `features.16.conv.0.0` drop to **15.15 dB** and **16.50 dB** activation SQNR prior to ReLU6 clamping.

![Layer-wise weight and activation SQNR and cross-channel range ratios](results/figures/06_layer_distributions_sqnr.png)

### 4.2 Selective Mixed-Precision Recovery

Ranking layers by ONNX Runtime leave-one-out FP32 exclusion gain and keeping the top-$K$ sensitive nodes in FP32 quantifies the accuracy-vs-size frontier under per-tensor PTQ:

| Model | Top-$K$ FP32 Layers | Test Top-1 (%) | ONNX Size (MB) | BS=1 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-18 | 0 (Full INT8 PTQ) | 94.07 | 10.71 | 1.48 |
| ResNet-18 | 2 | 94.07 | 11.55 | 1.53 |
| ResNet-18 | **4** (`layer2.0/2.1.conv2`, `conv1`, `layer1.1.conv2`) | **94.23** | **11.66** | 1.74 |
| ResNet-18 | 6 (adds `layer3.1.conv2`, `layer4.1.conv1`) | 94.25 | 20.10 | 1.75 |
| MobileNetV2 | 0 (Full INT8 PTQ, per-tensor) | 91.12 | 2.27 | 1.21 |
| MobileNetV2 | 2 (`features.12/17.conv.0.0`) | 91.08 | 2.87 | 1.23 |
| MobileNetV2 | 4 (adds `features.16.conv.0.0`, `features.1.conv.0.0`) | 91.02 | 3.31 | 1.25 |
| MobileNetV2 | 6 (adds `classifier.1`, `features.14.conv.0.0`) | 91.04 | 3.50 | 1.30 |

Excluding 4 early layers in ResNet-18 recovers 84% of the PTQ accuracy gap (94.07% -> 94.23%, within 0.03% of 94.26% FP32) for just **+0.95 MB**, whereas extending to $K=6$ includes a 512-channel `layer4` convolution (2.36M parameters) and nearly doubles the file size to **20.10 MB** for only +0.02% additional accuracy. On MobileNetV2, once AVX2 saturation is resolved via `reduce_range=True`, per-tensor PTQ is already within 0.29% of FP32 (91.12% vs. 91.41%); keeping 1-6 validation-ranked layers in FP32 adds up to +1.23 MB without beating uniform per-channel PTQ (**91.21%**, **2.49 MB**), because quantization noise is spread across many narrow depthwise and expansion stages rather than concentrated in a single layer. Calibration method ablation on ResNet-18 (`results/tables/calibration_method_ablation.csv`) showed MinMax (93.90%) and Entropy (93.90%) slightly outperforming Percentile 99.999% (93.78%) on 5,000 test samples.

![Selective mixed-precision recovery tradeoff](results/figures/07_sensitivity_mixed_precision.png)

---

## 5. AI Coding Tool Audit

### 5.1 Tools Used and Tasks Accelerated

I used **Antigravity (powered by Gemini)** for code scaffolding, experiment automation, debugging, and report drafting. It accelerated three parts of the workflow:
1. **Modular experiment scaffolding:** Structuring `src/` (`config.py`, `data.py`, `models.py`, `quantization.py`, `onnx_utils.py`, `sensitivity.py`) with checkpoint caching so interrupted runs did not retrain finished models.
2. **ONNX calibration and graph inspection utilities:** Implementing `LoaderCalibrationReader`, `quant_pre_process`, and per-node exclusion loops for leave-one-out sensitivity sweeps.
3. **Diagnostic visualization and notebook assembly:** Generating multi-panel matplotlib figures and executing the notebook cleanly with `nbconvert`.

### 5.2 Real Failures Diagnosed and Fixed

1. **Silent AVX2 `U8S8` Overflow in Default `quantize_static`:** The initial ONNX export helper omitted `reduce_range=True` when calling `quantize_static(..., per_channel=True, activation_type=QUInt8, weight_type=QInt8)`. While ResNet-18 appeared mostly functional (-0.81%), MobileNetV2 folded QAT collapsed to **28.25%** test accuracy. Isolating the 5-stage pipeline (PyTorch fake-quant 91.00% -> PyTorch `fbgemm` 90.99% -> folded FP32 91.22% -> ONNX FP32 91.22% -> ONNX INT8 28.25%) and verifying `lscpu` flags (`avx2`, no `avx512_vnni`) proved `vpmaddubsw` 16-bit saturation; enabling `reduce_range=True` recovered +59.25% on MobileNetV2 QAT and +3.00% on PTQ.
2. **Unsupported Direct QAT ONNX Export:** Standard PyTorch quantization examples suggest calling `torch.onnx.export` directly on a QAT model. Testing this immediately raised `UnsupportedOperatorError: aten::fused_moving_avg_obs_fake_quant` at opset 17. Implementing explicit BN-folding extraction (`extract_folded_fp32_from_qat`) and verifying numerical equivalence against the trained QAT checkpoints (`9.54e-7` ResNet-18, `2.15e-6` MobileNetV2) unblocked ONNX lowering.
3. **4 GB VRAM OOM and Float32 Reduction Drift:** Using a uniform batch size of 128 for QAT caused `torch.OutOfMemoryError` on MobileNetV2 (`ConvBnReLU2d._forward_approximate`), fixed via 32x4 gradient accumulation (`2,270 MiB` peak). Separately, computing activation cosine similarity over flattened multi-million-element tensors in `float32` produced values slightly above `1.0` (`1.0013`), which we caught by inspecting `resnet18_layer_distributions.csv` and fixed by casting to `float64`.
