#!/usr/bin/env python3
"""
Marine ID — BioCLIP-2 (ViT-L/14) -> BioCLIP-1 (ViT-B/16, 83 MB) Knowledge Distillation

Stage 1 (Teacher):
  - Loads BioCLIP-2 (`hf-hub:imageomics/bioclip-2`, ViT-L/14, 214M biological images)
    on Apple Silicon MPS GPU.
  - Extracts 2-view averaged (orig + hflip) 768-D embeddings for all 12,371 training
    photos and 2,164 held-out validation photos (exact same seed=42 split as
    `train_bioclip_finetune.py`), and caches them to disk.
  - Trains a WiSE-FT Teacher cosine head `[204, 768]`, logs Teacher Top-1 / Top-3 on
    the 2,164 held-out unseen photos, and caches calibrated Teacher Soft Logits
    `[12371, 204]` for every training photo.

Stage 2 (Student Distillation):
  - Loads our 83 MB BioCLIP-1 ViT-B/16 student (warm-started from
    `bioclip_finetuned_vitb16.pt`), unfreezes the top 6 Transformer blocks
    (`blocks[6..11]`) + `ln_post` + `proj` + cosine head.
  - Optimizes `0.45 * CE(label_smoothing=0.08) + 0.55 * KD(T=2.5)` against the
    BioCLIP-2 Teacher soft logits with underwater augmentations.
  - Sweeps WiSE-FT interpolation on the 2,164 held-out validation photos and saves
    `models/weights/bioclip_distilled_vitb16.pt` (drop-in for `export_coreml.py`,
    keeping the exact ~83 MB INT8 CoreML model size!).
"""

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import export_coreml
import train_bioclip_finetune as ft

DEFAULT_SPECIES_JSON = REPO_ROOT / "data" / "marine_species.json"
DEFAULT_TRAIN_DIR = Path("/tmp/MarineIDTrainData200")
DEFAULT_STUDENT_INIT = REPO_ROOT / "models" / "weights" / "bioclip_finetuned_vitb16.pt"
DEFAULT_OUT_CKPT = REPO_ROOT / "models" / "weights" / "bioclip_distilled_vitb16.pt"


class IndexedTwoViewDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], eval_tf):
        self.samples = samples
        self.eval_tf = eval_tf

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (10, 40, 80))
        return self.eval_tf(img), self.eval_tf(ImageOps.mirror(img)), label, idx


class DistillTrainDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, int]],
        teacher_logits: torch.Tensor,
        transform,
    ):
        self.samples = samples
        self.teacher_logits = teacher_logits
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (10, 40, 80))
        return self.transform(img), label, self.teacher_logits[idx]


def run_teacher_stage(
    train_dir: Path,
    species_json: Path,
    train_samples: list[tuple[Path, int]],
    val_samples: list[tuple[Path, int]],
    class_labels: list[str],
    prompt_groups: list[list[str]],
    num_marine: int,
    device: torch.device,
) -> torch.Tensor:
    """Extracts BioCLIP-2 ViT-L/14 features, trains WiSE-FT teacher head, returns [N_train, N_classes] logits."""
    cache_path = train_dir / "bioclip2_teacher_cache.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached.get("num_train") == len(train_samples)
            and cached.get("num_val") == len(val_samples)
            and cached.get("class_labels") == class_labels
        ):
            print(
                f"[INFO] Loaded cached BioCLIP-2 teacher logits from {cache_path} "
                f"(Teacher Val Top-1={cached.get('teacher_val_top1', 0):.2f}%, "
                f"Top-3={cached.get('teacher_val_top3', 0):.2f}%)",
                flush=True,
            )
            return cached["teacher_train_logits"]

    import open_clip

    t0 = time.time()
    print("[STAGE 1] Loading BioCLIP-2 (ViT-L/14) Teacher on MPS...", flush=True)
    t_model, _, t_preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    t_tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
    t_model = t_model.to(device).eval()

    # 1. BioCLIP-2 zero-shot text prototypes [204, 768]
    with torch.no_grad():
        per_cls = []
        for group in prompt_groups:
            toks = t_tokenizer(group).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
                tf = F.normalize(t_model.encode_text(toks).float(), dim=-1)
            per_cls.append(F.normalize(tf.mean(dim=0, keepdim=True), dim=-1).cpu())
        t_text_protos = torch.cat(per_cls, dim=0)  # [204, 768]

    def extract_2view_feats(samples: list[tuple[Path, int]], tag: str) -> tuple[torch.Tensor, torch.Tensor]:
        ds = IndexedTwoViewDataset(samples, t_preprocess)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
        feats_out = torch.zeros((len(samples), t_text_protos.shape[1]), dtype=torch.float32)
        labels_out = torch.zeros((len(samples),), dtype=torch.long)
        done = 0
        with torch.no_grad():
            for v1, v2, lbl, idx in loader:
                v1 = v1.to(device)
                v2 = v2.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
                    f1 = F.normalize(t_model.encode_image(v1).float(), dim=-1)
                    f2 = F.normalize(t_model.encode_image(v2).float(), dim=-1)
                f = F.normalize(0.5 * f1 + 0.5 * f2, dim=-1).cpu()
                feats_out[idx] = f
                labels_out[idx] = lbl
                done += len(idx)
                if done % 2560 == 0 or done == len(samples):
                    print(f"  [BioCLIP-2 {tag}] {done}/{len(samples)} ({time.time()-t0:.0f}s)", flush=True)
        return feats_out, labels_out

    X_tr, y_tr = extract_2view_feats(train_samples, "train")
    X_val, y_val = extract_2view_feats(val_samples, "val")

    # Free BioCLIP-2 visual encoder from MPS memory before student stage
    del t_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # Check BioCLIP-2 Zero-Shot accuracy on 2,164 unseen val photos
    with torch.no_grad():
        zs_logits = X_val @ t_text_protos[:num_marine].t()
        zs_t1 = (zs_logits.argmax(dim=-1) == y_val).float().mean().item() * 100.0
        zs_t3 = (zs_logits.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        print(
            f"[BioCLIP-2 Teacher Zero-Shot] Val Top-1={zs_t1:.2f}% (Top-3={zs_t3:.2f}%)",
            flush=True,
        )

    # Train high-accuracy Teacher cosine head [204, 768] + WiSE-FT
    diver_present = bool((y_tr == num_marine).any().item())
    num_trainable = num_marine + (1 if diver_present else 0)

    # Warm-start from 0.5 visual mean + 0.5 text prototype
    init_w = t_text_protos[:num_trainable].clone()
    for c in range(num_trainable):
        m = y_tr == c
        if m.any():
            vm = F.normalize(X_tr[m].mean(dim=0), dim=-1)
            init_w[c] = F.normalize(0.5 * vm + 0.5 * t_text_protos[c], dim=-1)

    t_w = nn.Parameter(init_w.to(device))
    t_fixed = t_text_protos[num_trainable:].to(device)
    t_ref = t_text_protos[:num_trainable].to(device)
    X_tr_d = X_tr.to(device)
    y_tr_d = y_tr.to(device)

    opt = torch.optim.AdamW([t_w], lr=0.03, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=140)
    for _ in range(140):
        opt.zero_grad()
        wn = torch.cat([F.normalize(t_w, dim=-1), t_fixed], dim=0)
        ce = F.cross_entropy((X_tr_d @ wn.t()) * 35.0, y_tr_d, label_smoothing=0.06)
        reg = 0.45 * (1.0 - (F.normalize(t_w, dim=-1) * t_ref).sum(dim=-1)).mean()
        (ce + reg).backward()
        opt.step()
        sched.step()

    # Pick best WiSE-FT alpha for Teacher on val set
    trained_t_w = F.normalize(t_w.detach().cpu(), dim=-1)
    best_t_alpha = 0.85
    best_t_head = None
    best_t1 = 0.0
    best_t3 = 0.0
    for alpha in (0.65, 0.75, 0.85, 0.92, 1.0):
        blended = torch.cat(
            [
                F.normalize((1.0 - alpha) * t_text_protos[:num_trainable] + alpha * trained_t_w, dim=-1),
                t_text_protos[num_trainable:],
            ],
            dim=0,
        )
        vl = X_val @ blended[:num_marine].t()
        t1 = (vl.argmax(dim=-1) == y_val).float().mean().item() * 100.0
        t3 = (vl.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        print(f"  [BioCLIP-2 Teacher WiSE-FT alpha={alpha:.2f}] Val Top-1={t1:.2f}% (Top-3={t3:.2f}%)", flush=True)
        if t1 >= best_t1:
            best_t1, best_t3 = t1, t3
            best_t_alpha = alpha
            best_t_head = blended

    # Generate calibrated soft logits for training distillation (scale=35.0 matches student train_scale)
    teacher_train_logits = (X_tr @ best_t_head.t()) * 35.0
    torch.save(
        {
            "class_labels": class_labels,
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "teacher_alpha": best_t_alpha,
            "teacher_val_top1": best_t1,
            "teacher_val_top3": best_t3,
            "teacher_train_logits": teacher_train_logits.half(),
        },
        cache_path,
    )
    print(
        f"[OK] Cached BioCLIP-2 Teacher logits (alpha={best_t_alpha:.2f}, "
        f"Teacher Val Top-1={best_t1:.2f}%, Top-3={best_t3:.2f}%) -> {cache_path}",
        flush=True,
    )
    return teacher_train_logits


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import open_clip

    parser = argparse.ArgumentParser(description="Distill BioCLIP-2 (ViT-L/14) -> BioCLIP-1 (ViT-B/16, 83MB)")
    parser.add_argument("--species-json", type=Path, default=DEFAULT_SPECIES_JSON)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--student-init", type=Path, default=DEFAULT_STUDENT_INIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_CKPT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--unfreeze-blocks", type=int, default=6)
    parser.add_argument("--backbone-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=6e-4)
    parser.add_argument("--kd-temp", type=float, default=2.5)
    parser.add_argument("--kd-weight", type=float, default=0.55)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    class_labels, prompt_groups = export_coreml.build_bioclip_prompt_ensemble(args.species_json)
    num_marine = len(class_labels) - len(export_coreml.NEGATIVE_BACKGROUND_ANCHORS)

    train_samples, val_samples = ft.build_splits(
        args.train_dir, class_labels, num_marine, val_ratio=0.15, seed=42
    )
    print(
        f"[INFO] Distillation Device={device} | Train={len(train_samples)} | Val={len(val_samples)} | "
        f"Unfreeze top {args.unfreeze_blocks} student ViT-B/16 blocks",
        flush=True,
    )

    # STAGE 1: BioCLIP-2 ViT-L/14 Teacher
    teacher_train_logits = run_teacher_stage(
        args.train_dir,
        args.species_json,
        train_samples,
        val_samples,
        class_labels,
        prompt_groups,
        num_marine,
        device,
    ).float()

    # STAGE 2: BioCLIP-1 ViT-B/16 Student (83 MB) Distillation
    print("[STAGE 2] Loading BioCLIP-1 ViT-B/16 Student (warm-started from fine-tuned checkpoint)...", flush=True)
    clip_model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    clip_model.eval()

    with torch.no_grad():
        per_cls = []
        for group in prompt_groups:
            tf = F.normalize(clip_model.encode_text(tokenizer(group)), dim=-1)
            per_cls.append(F.normalize(tf.mean(dim=0, keepdim=True), dim=-1))
        text_prototypes = torch.cat(per_cls, dim=0)
        logit_scale = float(clip_model.logit_scale.exp().item())

    visual = clip_model.visual
    orig_visual_sd = {k: v.detach().cpu().clone() for k, v in visual.state_dict().items()}

    init_head = text_prototypes.clone()
    if args.student_init.exists():
        ckpt_init = torch.load(args.student_init, map_location="cpu", weights_only=False)
        if ckpt_init.get("class_labels") == class_labels and "visual_state_dict" in ckpt_init:
            visual.load_state_dict(ckpt_init["visual_state_dict"], strict=True)
            init_head = F.normalize(ckpt_init["head_weights"].float(), dim=-1)
            print(
                f"[INFO] Warm-started student from {args.student_init} "
                f"(prev Val TTA Top-1={ckpt_init.get('val_tta_top1', 0):.2f}%)",
                flush=True,
            )

    prev_visual_sd = {k: v.detach().cpu().clone() for k, v in visual.state_dict().items()}
    prev_head = init_head.clone()
    visual = visual.to(device)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.55, 1.0), ratio=(0.80, 1.25), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        ft.RandomUnderwaterColorShift(p=0.35),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.22, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(ft.CLIP_MEAN, ft.CLIP_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(ft.CLIP_MEAN, ft.CLIP_STD),
    ])

    train_loader = DataLoader(
        DistillTrainDataset(train_samples, teacher_train_logits, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
    )
    val_loader = DataLoader(
        ft.DualViewValDataset(val_samples, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )

    backbone_params = ft.unfreeze_top_visual_blocks(visual, num_unfrozen_blocks=args.unfreeze_blocks)
    diver_present = any(lbl == num_marine for _, lbl in train_samples)
    num_trainable_rows = num_marine + (1 if diver_present else 0)

    trainable_head = nn.Parameter(init_head[:num_trainable_rows].clone().to(device))
    fixed_neg_head = text_prototypes[num_trainable_rows:].clone().to(device)
    text_ref = text_prototypes[:num_trainable_rows].clone().to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 0.05},
            {"params": [trainable_head], "lr": args.head_lr, "weight_decay": 1e-3},
        ]
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, len(train_loader) // 2)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    T = args.kd_temp
    kd_w = args.kd_weight
    ce_w = 1.0 - kd_w
    train_scale = 35.0
    best_t1 = 0.0
    best_visual_sd = None
    best_head_tensor = None

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        visual.train()
        running_loss = 0.0
        steps = 0
        ep_t0 = time.time()

        for imgs, targets, t_logits in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            t_logits = t_logits.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
                feats = F.normalize(visual(imgs).float(), dim=-1)
                w_norm = torch.cat([F.normalize(trainable_head, dim=-1), fixed_neg_head], dim=0)
                s_logits = (feats @ w_norm.t()) * train_scale

                ce_loss = F.cross_entropy(s_logits, targets, label_smoothing=0.08)
                kd_loss = F.kl_div(
                    F.log_softmax(s_logits / T, dim=-1),
                    F.softmax(t_logits / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
                reg_loss = 0.12 * (1.0 - (F.normalize(trainable_head, dim=-1) * text_ref).sum(dim=-1)).mean()
                loss = ce_w * ce_loss + kd_w * kd_loss + reg_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + [trainable_head], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            steps += 1

        if epoch % 2 == 0 or epoch == args.epochs:
            full_head = torch.cat([F.normalize(trainable_head.detach(), dim=-1), fixed_neg_head], dim=0)
            s1, s3, t1, t3 = ft.evaluate_dual_view(visual, full_head, val_loader, num_marine, device)
            print(
                f"  epoch {epoch:2d}/{args.epochs} | loss={running_loss/max(1,steps):.4f} | "
                f"val Single={s1:.2f}% (Top3={s3:.2f}%) | TTA={t1:.2f}% (Top3={t3:.2f}%) | "
                f"{time.time()-ep_t0:.1f}s",
                flush=True,
            )
            if t1 > best_t1:
                best_t1 = t1
                best_visual_sd = {k: v.detach().cpu().clone() for k, v in visual.state_dict().items()}
                best_head_tensor = full_head.detach().cpu().clone()
        else:
            print(
                f"  epoch {epoch:2d}/{args.epochs} | loss={running_loss/max(1,steps):.4f} | "
                f"{time.time()-ep_t0:.1f}s",
                flush=True,
            )

    # WiSE-FT sweep blending distilled student with previous fine-tuned student
    print("[INFO] Sweeping WiSE-FT blend (prev fine-tuned <-> distilled student)...", flush=True)
    best_alpha = 1.0
    best_metrics = (0.0, 0.0, 0.0, 0.0)
    best_final_sd = best_visual_sd
    best_final_head = best_head_tensor

    for alpha in (0.50, 0.70, 0.85, 1.00):
        blended_sd = ft.blend_state_dicts(prev_visual_sd, best_visual_sd, alpha)
        visual.load_state_dict({k: v.to(device) for k, v in blended_sd.items()})
        blended_head = torch.cat(
            [
                F.normalize(
                    (1.0 - alpha) * prev_head[:num_trainable_rows] + alpha * best_head_tensor[:num_trainable_rows],
                    dim=-1,
                ),
                text_prototypes[num_trainable_rows:],
            ],
            dim=0,
        )
        s1, s3, t1, t3 = ft.evaluate_dual_view(visual, blended_head, val_loader, num_marine, device)
        print(
            f"  Blend alpha={alpha:.2f} -> Single Top-1={s1:.2f}% (Top-3={s3:.2f}%) | "
            f"TTA Top-1={t1:.2f}% (Top-3={t3:.2f}%)",
            flush=True,
        )
        if t1 >= best_metrics[2]:
            best_alpha = alpha
            best_metrics = (s1, s3, t1, t3)
            best_final_sd = blended_sd
            best_final_head = blended_head

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "class_labels": class_labels,
            "visual_state_dict": best_final_sd,
            "head_weights": best_final_head.cpu(),
            "logit_scale": logit_scale,
            "wise_alpha": best_alpha,
            "val_single_top1": best_metrics[0],
            "val_single_top3": best_metrics[1],
            "val_tta_top1": best_metrics[2],
            "val_tta_top3": best_metrics[3],
            "num_train_photos": len(train_samples),
            "num_val_photos": len(val_samples),
        },
        args.output,
    )
    print(
        f"[OK] Saved distilled 83MB BioCLIP student to {args.output} "
        f"(Val TTA Top-1={best_metrics[2]:.2f}%, Top-3={best_metrics[3]:.2f}%, total {time.time()-t_start:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
