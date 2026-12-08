#!/usr/bin/env python3
"""
Marine ID — End-to-End BioCLIP ViT-B/16 Fine-Tuning on Apple Silicon MPS (`train_bioclip_finetune.py`)

Unfreezes the top 4 Transformer blocks (`blocks[8..11]`) + `ln_post` + `proj`
of BioCLIP ViT-B/16 alongside a normalized cosine classification head for all
200 marine species + negative anchors, keeping the exported INT8 CoreML model
at the exact same ~83 MB footprint while pushing 200-species Top-1 accuracy
toward 90%+.

Key design choices:
- Stratified 85/15 per-species split (zero leakage; ~2,300 held-out validation photos).
- Underwater-specific augmentations (random blue-green red-channel attenuation,
  RandomResizedCrop(0.55..1.0), horizontal flip, color jitter).
- Differential learning rates (backbone 4e-5 vs cosine head 1.5e-3) + cosine schedule
  + label smoothing (0.10) + text-prototype anchor regularization.
- Post-training WiSE-FT weight-space interpolation sweep on the held-out validation
  set, evaluated with both single-view and dual-view underwater color-restored TTA.
"""

import argparse
import copy
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

DEFAULT_SPECIES_JSON = REPO_ROOT / "data" / "marine_species.json"
DEFAULT_TRAIN_DIR = Path("/tmp/MarineIDTrainData200")
DEFAULT_CKPT_OUT = REPO_ROOT / "models" / "weights" / "bioclip_finetuned_vitb16.pt"

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def restore_underwater_color(img: Image.Image, strength: float = 0.45) -> Image.Image:
    """Mild Gray-World / red-channel compensation matching iOS ScanEngine's TTA View 2."""
    arr = np.asarray(img, dtype=np.float32)
    means = arr.mean(axis=(0, 1))  # R, G, B
    gray = float(means.mean())
    if gray < 5.0:
        return img
    gains = np.clip(gray / np.maximum(means, 8.0), 0.85, 1.55)
    # Blend toward balanced channels with `strength` so strobed macro photos aren't over-shifted
    eff_gains = 1.0 + strength * (gains - 1.0)
    out = np.clip(arr * eff_gains.reshape(1, 1, 3), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out)


class RandomUnderwaterColorShift:
    """Simulates depth-dependent red absorption and green/blue scatter during training."""

    def __init__(self, p: float = 0.35):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.asarray(img, dtype=np.float32)
        r_scale = random.uniform(0.52, 0.88)
        g_scale = random.uniform(0.88, 1.04)
        b_scale = random.uniform(0.98, 1.15)
        arr[:, :, 0] *= r_scale
        arr[:, :, 1] *= g_scale
        arr[:, :, 2] *= b_scale
        return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))


class MarinePhotoDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (10, 40, 80))
        return self.transform(img), label


class DualViewValDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], eval_transform):
        self.samples = samples
        self.eval_transform = eval_transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (10, 40, 80))
        v1 = self.eval_transform(img)
        v2 = self.eval_transform(restore_underwater_color(img, strength=0.45))
        return v1, v2, label


def build_splits(
    train_dir: Path,
    class_labels: list[str],
    num_marine: int,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    trainable_indices = list(range(num_marine))
    diver_idx = class_labels.index("__neg_diver") if "__neg_diver" in class_labels else -1
    if diver_idx >= 0 and (train_dir / "__neg_diver").exists():
        trainable_indices.append(diver_idx)

    for idx in trainable_indices:
        sid = class_labels[idx]
        sp_dir = train_dir / sid
        if not sp_dir.exists():
            continue
        paths = sorted(sp_dir.glob("*.jpg"))
        if not paths:
            continue
        rng.shuffle(paths)
        if idx < num_marine and len(paths) >= 6:
            n_val = max(1, int(round(len(paths) * val_ratio)))
            for p in paths[:n_val]:
                val_samples.append((p, idx))
            for p in paths[n_val:]:
                train_samples.append((p, idx))
        else:
            for p in paths:
                train_samples.append((p, idx))

    return train_samples, val_samples


@torch.no_grad()
def evaluate_dual_view(
    visual: nn.Module,
    head_weights: torch.Tensor,
    val_loader: DataLoader,
    num_marine: int,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Returns (single_top1, single_top3, tta_top1, tta_top3) in percentage."""
    visual.eval()
    w = F.normalize(head_weights[:num_marine].to(device), dim=-1)

    s1_correct = 0
    s3_correct = 0
    t1_correct = 0
    t3_correct = 0
    total = 0

    for v1, v2, labels in val_loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
            f1 = F.normalize(visual(v1).float(), dim=-1)
            f2 = F.normalize(visual(v2).float(), dim=-1)

        logits1 = (f1 @ w.t()) * 100.0
        logits2 = (f2 @ w.t()) * 100.0
        probs_tta = 0.60 * F.softmax(logits1, dim=-1) + 0.40 * F.softmax(logits2, dim=-1)

        s1_correct += int((logits1.argmax(dim=-1) == labels).sum().item())
        s3_correct += int((logits1.topk(3, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1).sum().item())
        t1_correct += int((probs_tta.argmax(dim=-1) == labels).sum().item())
        t3_correct += int((probs_tta.topk(3, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1).sum().item())
        total += int(labels.size(0))

    if total == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        100.0 * s1_correct / total,
        100.0 * s3_correct / total,
        100.0 * t1_correct / total,
        100.0 * t3_correct / total,
    )


def unfreeze_top_visual_blocks(visual: nn.Module, num_unfrozen_blocks: int = 4) -> list[nn.Parameter]:
    for p in visual.parameters():
        p.requires_grad = False

    trainable: list[nn.Parameter] = []
    # OpenCLIP ViT-B/16 structure: visual.transformer.resblocks (12 blocks), visual.ln_post, visual.proj
    resblocks = visual.transformer.resblocks
    start_idx = max(0, len(resblocks) - num_unfrozen_blocks)
    for idx in range(start_idx, len(resblocks)):
        for p in resblocks[idx].parameters():
            p.requires_grad = True
            trainable.append(p)

    if hasattr(visual, "ln_post") and visual.ln_post is not None:
        for p in visual.ln_post.parameters():
            p.requires_grad = True
            trainable.append(p)
    if hasattr(visual, "proj") and visual.proj is not None:
        visual.proj.requires_grad = True
        trainable.append(visual.proj)

    return trainable


def blend_state_dicts(orig_sd: dict, tuned_sd: dict, alpha: float) -> dict:
    blended = {}
    for k, v_orig in orig_sd.items():
        v_tuned = tuned_sd[k]
        if v_orig.is_floating_point():
            blended[k] = ((1.0 - alpha) * v_orig.float() + alpha * v_tuned.float()).to(v_orig.dtype)
        else:
            blended[k] = v_tuned.clone()
    return blended


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import open_clip
    import export_coreml

    parser = argparse.ArgumentParser(description="End-to-End BioCLIP Fine-Tuning on Apple Silicon MPS")
    parser.add_argument("--model-id", default="hf-hub:imageomics/bioclip", help="OpenCLIP BioCLIP model ID")
    parser.add_argument("--species-json", type=Path, default=DEFAULT_SPECIES_JSON)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_CKPT_OUT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=4e-5)
    parser.add_argument("--head-lr", type=float, default=1.5e-3)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    class_labels, prompt_groups = export_coreml.build_bioclip_prompt_ensemble(args.species_json)
    num_marine = len(class_labels) - len(export_coreml.NEGATIVE_BACKGROUND_ANCHORS)

    print(
        f"[INFO] Model={args.model_id} | Device={device} | Classes={len(class_labels)} ({num_marine} marine + 4 negative) | "
        f"Unfreeze top {args.unfreeze_blocks} ViT blocks | Epochs={args.epochs}",
        flush=True,
    )

    clip_model, _, _ = open_clip.create_model_and_transforms(args.model_id)
    tokenizer = open_clip.get_tokenizer(args.model_id)
    clip_model.eval()

    # Precompute BioCLIP zero-shot text prototypes [N_classes, 512]
    with torch.no_grad():
        per_class = []
        for group in prompt_groups:
            tf = F.normalize(clip_model.encode_text(tokenizer(group)), dim=-1)
            per_class.append(F.normalize(tf.mean(dim=0, keepdim=True), dim=-1))
        text_prototypes = torch.cat(per_class, dim=0)  # [204, 512]
        logit_scale = float(clip_model.logit_scale.exp().item())

    visual = clip_model.visual
    orig_visual_sd = {k: v.detach().cpu().clone() for k, v in visual.state_dict().items()}
    visual = visual.to(device)

    train_samples, val_samples = build_splits(
        args.train_dir, class_labels, num_marine, val_ratio=args.val_ratio
    )
    print(f"[INFO] Dataset split: {len(train_samples)} train photos, {len(val_samples)} held-out val photos.", flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.55, 1.0), ratio=(0.80, 1.25), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        RandomUnderwaterColorShift(p=0.35),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.22, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])

    train_loader = DataLoader(
        MarinePhotoDataset(train_samples, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        DualViewValDataset(val_samples, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )

    # Zero-shot baseline on held-out validation set
    zs_s1, zs_s3, zs_t1, zs_t3 = evaluate_dual_view(visual, text_prototypes, val_loader, num_marine, device)
    print(
        f"[BASELINE Zero-Shot] Single Top-1={zs_s1:.2f}% (Top-3={zs_s3:.2f}%) | "
        f"Dual-View TTA Top-1={zs_t1:.2f}% (Top-3={zs_t3:.2f}%)",
        flush=True,
    )

    # Unfreeze top 4 visual Transformer blocks + cosine head (marine + __neg_diver)
    backbone_params = unfreeze_top_visual_blocks(visual, num_unfrozen_blocks=args.unfreeze_blocks)
    diver_present = any(lbl == num_marine for _, lbl in train_samples)
    num_trainable_rows = num_marine + (1 if diver_present else 0)

    trainable_head = nn.Parameter(text_prototypes[:num_trainable_rows].clone().to(device))
    fixed_neg_head = text_prototypes[num_trainable_rows:].clone().to(device)
    text_ref = text_prototypes[:num_trainable_rows].clone().to(device)

    n_backbone_params = sum(p.numel() for p in backbone_params)
    print(
        f"[INFO] Trainable params: backbone={n_backbone_params/1e6:.2f}M, "
        f"head={trainable_head.numel()/1e3:.1f}K (rows={num_trainable_rows})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 0.05},
            {"params": [trainable_head], "lr": args.head_lr, "weight_decay": 1e-3},
        ]
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, len(train_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_scale = 35.0
    anchor_reg = 0.20
    best_val_t1 = 0.0
    best_visual_sd = None
    best_head_tensor = None

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        visual.train()
        running_loss = 0.0
        steps = 0
        ep_t0 = time.time()

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
                feats = F.normalize(visual(imgs).float(), dim=-1)
                w_norm = torch.cat([F.normalize(trainable_head, dim=-1), fixed_neg_head], dim=0)
                logits = (feats @ w_norm.t()) * train_scale
                ce_loss = F.cross_entropy(logits, targets, label_smoothing=0.10)
                reg_loss = anchor_reg * (1.0 - (F.normalize(trainable_head, dim=-1) * text_ref).sum(dim=-1)).mean()
                loss = ce_loss + reg_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + [trainable_head], max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1

        if device.type == "mps":
            torch.mps.empty_cache()

        # Evaluate every epoch when epochs <= 8 (or every 2 epochs otherwise) and checkpoint best immediately
        if args.epochs <= 8 or epoch % 2 == 0 or epoch == args.epochs:
            full_head = torch.cat([F.normalize(trainable_head.detach(), dim=-1), fixed_neg_head], dim=0)
            s1, s3, t1, t3 = evaluate_dual_view(visual, full_head, val_loader, num_marine, device)
            print(
                f"  epoch {epoch:2d}/{args.epochs} | loss={running_loss/max(1,steps):.4f} | "
                f"val Single={s1:.2f}% (Top3={s3:.2f}%) | TTA={t1:.2f}% (Top3={t3:.2f}%) | "
                f"{time.time()-ep_t0:.1f}s",
                flush=True,
            )
            if t1 > best_val_t1:
                best_val_t1 = t1
                best_visual_sd = {k: v.detach().cpu().clone() for k, v in visual.state_dict().items()}
                best_head_tensor = full_head.detach().cpu().clone()
                args.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_id": args.model_id,
                        "class_labels": class_labels,
                        "visual_state_dict": best_visual_sd,
                        "head_weights": best_head_tensor.cpu(),
                        "logit_scale": logit_scale,
                        "wise_alpha": 1.0,
                        "val_single_top1": s1,
                        "val_single_top3": s3,
                        "val_tta_top1": t1,
                        "val_tta_top3": t3,
                        "num_train_photos": len(train_samples),
                        "num_val_photos": len(val_samples),
                    },
                    args.output,
                )
        else:
            print(
                f"  epoch {epoch:2d}/{args.epochs} | loss={running_loss/max(1,steps):.4f} | "
                f"{time.time()-ep_t0:.1f}s",
                flush=True,
            )

    # WiSE-FT weight-space ensembling sweep on held-out validation set
    print("[INFO] Sweeping WiSE-FT interpolation alpha on held-out validation set...", flush=True)
    best_alpha = 1.0
    best_wise_metrics = (0.0, 0.0, 0.0, 0.0)
    best_final_visual_sd = best_visual_sd
    best_final_head = best_head_tensor

    for alpha in (0.75, 0.85, 0.92, 1.0):
        blended_sd = blend_state_dicts(orig_visual_sd, best_visual_sd, alpha)
        visual.load_state_dict({k: v.to(device) for k, v in blended_sd.items()})
        blended_head = torch.cat(
            [
                F.normalize(
                    (1.0 - alpha) * text_prototypes[:num_trainable_rows] + alpha * best_head_tensor[:num_trainable_rows],
                    dim=-1,
                ),
                text_prototypes[num_trainable_rows:],
            ],
            dim=0,
        )
        s1, s3, t1, t3 = evaluate_dual_view(visual, blended_head, val_loader, num_marine, device)
        print(
            f"  WiSE-FT alpha={alpha:.2f} -> Single Top-1={s1:.2f}% (Top-3={s3:.2f}%) | "
            f"TTA Top-1={t1:.2f}% (Top-3={t3:.2f}%)",
            flush=True,
        )
        if t1 >= best_wise_metrics[2]:
            best_alpha = alpha
            best_wise_metrics = (s1, s3, t1, t3)
            best_final_visual_sd = blended_sd
            best_final_head = blended_head

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_id": args.model_id,
            "class_labels": class_labels,
            "visual_state_dict": best_final_visual_sd,
            "head_weights": best_final_head.cpu(),
            "logit_scale": logit_scale,
            "wise_alpha": best_alpha,
            "val_single_top1": best_wise_metrics[0],
            "val_single_top3": best_wise_metrics[1],
            "val_tta_top1": best_wise_metrics[2],
            "val_tta_top3": best_wise_metrics[3],
            "num_train_photos": len(train_samples),
            "num_val_photos": len(val_samples),
        },
        args.output,
    )
    print(
        f"[OK] Saved fine-tuned BioCLIP checkpoint to {args.output} "
        f"(best alpha={best_alpha:.2f}, Val TTA Top-1={best_wise_metrics[2]:.2f}%, "
        f"Top-3={best_wise_metrics[3]:.2f}%, total {time.time()-t_start:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
