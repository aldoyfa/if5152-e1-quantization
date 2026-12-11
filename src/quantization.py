import copy
import time
from pathlib import Path

import torch
import torch.nn as nn

from .config import Settings
from .models import evaluate_torch_model


def _get_ptq_qconfig(backend: str):
    if backend == 'fbgemm':
        return torch.ao.quantization.get_default_qconfig('fbgemm')
    if backend == 'qnnpack':
        return torch.ao.quantization.get_default_qconfig('qnnpack')
    raise ValueError(f'Unsupported backend: {backend}')


def _get_qat_qconfig(backend: str):
    if backend == 'fbgemm':
        return torch.ao.quantization.get_default_qat_qconfig('fbgemm')
    if backend == 'qnnpack':
        return torch.ao.quantization.get_default_qat_qconfig('qnnpack')
    raise ValueError(f'Unsupported backend: {backend}')


def run_pytorch_ptq(
    fp32_model: nn.Module,
    calib_loader,
    backend: str = 'fbgemm',
) -> nn.Module:
    torch.backends.quantized.engine = backend
    model = copy.deepcopy(fp32_model).to('cpu').eval()
    model.fuse_model(is_qat=False)
    model.qconfig = _get_ptq_qconfig(backend)
    torch.ao.quantization.prepare(model, inplace=True)

    with torch.no_grad():
        for images, _ in calib_loader:
            model(images)

    torch.ao.quantization.convert(model, inplace=True)
    return model


def _fold_bn_conv_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.size(0))
        gamma = bn.weight.detach().clone()
        beta = bn.bias.detach().clone()
        mean = bn.running_mean.detach().clone()
        var = bn.running_var.detach().clone()
        inv_std = torch.rsqrt(var + bn.eps)
        scale = gamma * inv_std
        fused.weight.copy_(w * scale.reshape(-1, 1, 1, 1))
        fused.bias.copy_((b - mean) * scale + beta)
    return fused


def extract_folded_fp32_from_qat(qat_model: nn.Module) -> nn.Module:
    model = copy.deepcopy(qat_model).to('cpu').eval()

    def _strip(module: nn.Module):
        for name, child in list(module.named_children()):
            cls_name = child.__class__.__name__
            if cls_name in ('QuantStub', 'DeQuantStub', 'FakeQuantize', 'FusedMovingAvgObsFakeQuantize'):
                setattr(module, name, nn.Identity())
            elif hasattr(child, 'bn') and isinstance(child, nn.Conv2d):
                folded = _fold_bn_conv_pair(child, child.bn)
                if 'ReLU' in cls_name:
                    setattr(module, name, nn.Sequential(folded, nn.ReLU(inplace=True)))
                else:
                    setattr(module, name, folded)
            elif hasattr(child, 'weight_fake_quant') and isinstance(child, nn.Linear):
                lin = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None)
                with torch.no_grad():
                    lin.weight.copy_(child.weight.detach())
                    if child.bias is not None:
                        lin.bias.copy_(child.bias.detach())
                setattr(module, name, lin)
            elif hasattr(child, 'weight_fake_quant') and isinstance(child, nn.Conv2d):
                conv = nn.Conv2d(
                    child.in_channels,
                    child.out_channels,
                    child.kernel_size,
                    stride=child.stride,
                    padding=child.padding,
                    dilation=child.dilation,
                    groups=child.groups,
                    bias=child.bias is not None,
                )
                with torch.no_grad():
                    conv.weight.copy_(child.weight.detach())
                    if child.bias is not None:
                        conv.bias.copy_(child.bias.detach())
                setattr(module, name, conv)
            elif hasattr(child, 'activation_post_process'):
                child.activation_post_process = nn.Identity()
                _strip(child)
            else:
                _strip(child)

    _strip(model)
    return model


def train_pytorch_qat(
    fp32_model: nn.Module,
    loaders: dict,
    device: torch.device,
    model_name: str = 'resnet18',
    backend: str = 'fbgemm',
    cfg: Settings = Settings,
    epochs: int | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, nn.Module, dict]:
    epochs = epochs or cfg.MODEL_HPARAMS[model_name].get('qat_epochs', cfg.QAT_EPOCHS)
    hp = cfg.MODEL_HPARAMS[model_name]
    micro_batch = hp.get('qat_micro_batch', cfg.BATCH_SIZE)
    torch.backends.quantized.engine = backend

    qat_model = copy.deepcopy(fp32_model).to('cpu')
    qat_model.train()
    qat_model.fuse_model(is_qat=True)
    qat_model.qconfig = _get_qat_qconfig(backend)
    torch.ao.quantization.prepare_qat(qat_model, inplace=True)

    if checkpoint_path is not None and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        qat_model.load_state_dict(payload['state_dict'])
        qat_model.eval()
        converted = torch.ao.quantization.convert(copy.deepcopy(qat_model), inplace=False)
        return qat_model, converted, payload['history']

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    qat_model = qat_model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.SGD(
        qat_model.parameters(),
        lr=hp['qat_lr'],
        momentum=cfg.MOMENTUM,
        weight_decay=hp['wd'],
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        'train_loss': [],
        'train_top1': [],
        'val_loss': [],
        'val_top1': [],
        'lr': [],
        'epoch_time_s': [],
        'micro_batch_size': micro_batch,
    }
    best_val = -1.0
    best_state = None
    freeze_epoch = max(1, epochs - 2)
    t_start = time.perf_counter()

    for epoch in range(epochs):
        t0 = time.perf_counter()
        qat_model.train()
        if epoch >= freeze_epoch:
            qat_model.apply(torch.ao.quantization.disable_observer)
            qat_model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)

        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, targets in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            batch_len = targets.size(0)
            if micro_batch < batch_len:
                img_chunks = images.split(micro_batch)
                tgt_chunks = targets.split(micro_batch)
                for img_c, tgt_c in zip(img_chunks, tgt_chunks):
                    img_c = img_c.to(device, non_blocking=True)
                    tgt_c = tgt_c.to(device, non_blocking=True)
                    logits = qat_model(img_c)
                    loss = criterion(logits, tgt_c)
                    (loss * (tgt_c.size(0) / batch_len)).backward()
                    running_loss += loss.item() * tgt_c.size(0)
                    running_correct += (logits.argmax(dim=1) == tgt_c).sum().item()
                    total += tgt_c.size(0)
            else:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = qat_model(images)
                loss = criterion(logits, targets)
                loss.backward()
                running_loss += loss.item() * targets.size(0)
                running_correct += (logits.argmax(dim=1) == targets).sum().item()
                total += targets.size(0)
            optimizer.step()

        scheduler.step()
        val_metrics = evaluate_torch_model(qat_model, loaders['val'], device)
        elapsed = time.perf_counter() - t0

        history['train_loss'].append(running_loss / total)
        history['train_top1'].append(100.0 * running_correct / total)
        history['val_loss'].append(val_metrics['loss'])
        history['val_top1'].append(val_metrics['top1'])
        history['lr'].append(optimizer.param_groups[0]['lr'])
        history['epoch_time_s'].append(elapsed)

        if val_metrics['top1'] > best_val:
            best_val = val_metrics['top1']
            best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}

    total_time = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == 'cuda'
        else 0.0
    )
    history['total_time_s'] = total_time
    history['peak_vram_mb'] = peak_vram_mb
    history['best_val_top1'] = best_val

    qat_model = qat_model.to('cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    qat_model.load_state_dict(best_state)
    qat_model.eval()
    converted = torch.ao.quantization.convert(copy.deepcopy(qat_model), inplace=False)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': best_state, 'history': history}, checkpoint_path)

    return qat_model, converted, history
