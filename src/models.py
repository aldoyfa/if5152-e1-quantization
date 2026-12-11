import time

import torch
import torch.nn as nn
from torchvision.models.quantization import mobilenet_v2, resnet18

from .config import Settings


def build_model(model_name: str, num_classes: int = Settings.NUM_CLASSES) -> nn.Module:
    if model_name == 'resnet18':
        model = resnet18(weights=None, quantize=False)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == 'mobilenet_v2':
        model = mobilenet_v2(weights=None, quantize=False)
        model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        model.features[2].conv[1][0].stride = (1, 1)
        model.features[4].conv[1][0].stride = (1, 1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    raise ValueError(f'Unsupported model: {model_name}')


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate_torch_model(
    model: nn.Module,
    loader,
    device: torch.device,
    max_samples: int | None = None,
) -> dict:
    model.eval()
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()

    for images, targets in loader:
        if max_samples is not None and total + targets.size(0) > max_samples:
            keep = max_samples - total
            images = images[:keep]
            targets = targets[:keep]
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_sum += loss.item() * targets.size(0)
        preds_top1 = logits.argmax(dim=1)
        correct_top1 += (preds_top1 == targets).sum().item()
        top5 = logits.topk(5, dim=1).indices
        correct_top5 += top5.eq(targets.view(-1, 1)).any(dim=1).sum().item()
        total += targets.size(0)
        if max_samples is not None and total >= max_samples:
            break

    return {
        'loss': loss_sum / total,
        'top1': 100.0 * correct_top1 / total,
        'top5': 100.0 * correct_top5 / total,
        'samples': total,
    }


def train_fp32_model(
    model_name: str,
    loaders: dict,
    device: torch.device,
    cfg: Settings = Settings,
    epochs: int | None = None,
    checkpoint_path=None,
) -> tuple[nn.Module, dict]:
    epochs = epochs or cfg.FP32_EPOCHS
    model = build_model(model_name, cfg.NUM_CLASSES).to(device)

    if checkpoint_path is not None and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(payload['state_dict'])
        return model, payload['history']

    hp = cfg.MODEL_HPARAMS[model_name]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=hp['fp32_lr'],
        momentum=cfg.MOMENTUM,
        weight_decay=hp['wd'],
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    history = {
        'train_loss': [],
        'train_top1': [],
        'val_loss': [],
        'val_top1': [],
        'lr': [],
        'epoch_time_s': [],
    }
    best_val = -1.0
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(epochs):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, targets in loaders['train']:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * targets.size(0)
            running_correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

        scheduler.step()
        val_metrics = evaluate_torch_model(model, loaders['val'], device)
        elapsed = time.perf_counter() - t0

        history['train_loss'].append(running_loss / total)
        history['train_top1'].append(100.0 * running_correct / total)
        history['val_loss'].append(val_metrics['loss'])
        history['val_top1'].append(val_metrics['top1'])
        history['lr'].append(optimizer.param_groups[0]['lr'])
        history['epoch_time_s'].append(elapsed)

        if val_metrics['top1'] > best_val:
            best_val = val_metrics['top1']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    total_time = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == 'cuda'
        else 0.0
    )
    history['total_time_s'] = total_time
    history['peak_vram_mb'] = peak_vram_mb
    history['best_val_top1'] = best_val

    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': best_state, 'history': history}, checkpoint_path)

    return model, history
