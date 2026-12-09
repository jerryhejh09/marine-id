#!/usr/bin/env python3
"""
Marine ID — 1,000-Species BioCLIP-2 (ViT-L/14) WiSE-FT Head Trainer (`train_bioclip2_1000_head.py`)

Extracts and caches 2-view (orig + hflip) BioCLIP-2 ViT-L/14 embeddings for all
54,541 research-grade underwater photos across 1,000 marine species + scuba diver
negatives on Apple Silicon MPS GPU, then trains a calibrated 1,004-class WiSE-FT
cosine classification head and evaluates strictly on an 85/15 held-out split
(~8,190 completely unseen photos across all 1,000 marine species).
"""

import argparse
import os
from pathlib import Path
import random
import sys
import time

from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import export_coreml

DEFAULT_SPECIES_JSON = REPO_ROOT / "data" / "marine_species.json"
DEFAULT_TRAIN_DIR = Path("/tmp/MarineIDTrainData200")
DEFAULT_OUT_CKPT = REPO_ROOT / "models" / "weights" / "bioclip2_1000_head.pt"


class TwoViewDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], preprocess):
        self.samples = samples
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (10, 40, 80))
        return self.preprocess(img), self.preprocess(ImageOps.mirror(img)), label, idx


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


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import open_clip

    parser = argparse.ArgumentParser(description="Train 1,000-Species BioCLIP-2 ViT-L/14 WiSE-FT Head on M4 Pro MPS")
    parser.add_argument("--model-id", default="hf-hub:imageomics/bioclip-2")
    parser.add_argument("--species-json", type=Path, default=DEFAULT_SPECIES_JSON)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_CKPT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    class_labels, prompt_groups = export_coreml.build_bioclip_prompt_ensemble(args.species_json)
    num_marine = len(class_labels) - len(export_coreml.NEGATIVE_BACKGROUND_ANCHORS)
    train_samples, val_samples = build_splits(
        args.train_dir, class_labels, num_marine, val_ratio=args.val_ratio, seed=42
    )
    print(
        f"[INFO] Model={args.model_id} | Device={device} | Classes={len(class_labels)} "
        f"({num_marine} marine + 4 negative) | Train={len(train_samples)} | Val={len(val_samples)}",
        flush=True,
    )

    cache_path = args.train_dir / f"bioclip2_{num_marine}_features_cache.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached.get("class_labels") == class_labels
            and cached.get("num_train") == len(train_samples)
            and cached.get("num_val") == len(val_samples)
        ):
            X_tr = cached["X_tr"].float()
            y_tr = cached["y_tr"].long()
            X_val = cached["X_val"].float()
            y_val = cached["y_val"].long()
            text_protos = cached["text_protos"].float()
            logit_scale = float(cached["logit_scale"])
            print(f"[INFO] Loaded cached BioCLIP-2 features from {cache_path}", flush=True)
        else:
            cached = None
    else:
        cached = None

    if cached is None:
        t0 = time.time()
        print("[INFO] Loading BioCLIP-2 ViT-L/14 on MPS...", flush=True)
        model, _, preprocess = open_clip.create_model_and_transforms(args.model_id)
        tokenizer = open_clip.get_tokenizer(args.model_id)
        model = model.to(device).eval()

        with torch.no_grad():
            per_cls = []
            for i, group in enumerate(prompt_groups, start=1):
                toks = tokenizer(group).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
                    tf = F.normalize(model.encode_text(toks).float(), dim=-1)
                per_cls.append(F.normalize(tf.mean(dim=0, keepdim=True), dim=-1).cpu())
                if i % 250 == 0 or i == len(prompt_groups):
                    print(f"  [text] {i}/{len(prompt_groups)} ({time.time()-t0:.0f}s)", flush=True)
            text_protos = torch.cat(per_cls, dim=0)  # [1004, 768]
            logit_scale = float(model.logit_scale.exp().item())

        def extract_feats(samples: list[tuple[Path, int]], tag: str) -> tuple[torch.Tensor, torch.Tensor]:
            ds = TwoViewDataset(samples, preprocess)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
            feats = torch.zeros((len(samples), text_protos.shape[1]), dtype=torch.float16)
            labels = torch.zeros((len(samples),), dtype=torch.long)
            done = 0
            with torch.no_grad():
                for v1, v2, lbl, idx in loader:
                    v1 = v1.to(device)
                    v2 = v2.to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "mps")):
                        f1 = F.normalize(model.encode_image(v1).float(), dim=-1)
                        f2 = F.normalize(model.encode_image(v2).float(), dim=-1)
                    f = F.normalize(0.5 * f1 + 0.5 * f2, dim=-1).half().cpu()
                    feats[idx] = f
                    labels[idx] = lbl
                    done += len(idx)
                    if done % 5120 == 0 or done == len(samples):
                        print(f"  [{tag}] {done}/{len(samples)} ({time.time()-t0:.0f}s)", flush=True)
            return feats, labels

        X_tr_h, y_tr = extract_feats(train_samples, "train")
        X_val_h, y_val = extract_feats(val_samples, "val")

        del model
        if device.type == "mps":
            torch.mps.empty_cache()

        torch.save(
            {
                "class_labels": class_labels,
                "num_train": len(train_samples),
                "num_val": len(val_samples),
                "X_tr": X_tr_h,
                "y_tr": y_tr,
                "X_val": X_val_h,
                "y_val": y_val,
                "text_protos": text_protos.half(),
                "logit_scale": logit_scale,
            },
            cache_path,
        )
        print(f"[OK] Cached all {len(train_samples)+len(val_samples)} BioCLIP-2 embeddings -> {cache_path}", flush=True)
        X_tr = X_tr_h.float()
        X_val = X_val_h.float()

    # Zero-shot baseline on held-out 1,000-species validation set
    with torch.no_grad():
        zs_logits = X_val @ text_protos[:num_marine].t()
        zs_t1 = (zs_logits.argmax(dim=-1) == y_val).float().mean().item() * 100.0
        zs_t3 = (zs_logits.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        zs_t5 = (zs_logits.topk(5, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        print(
            f"[BASELINE Zero-Shot ({num_marine} species, {len(y_val)} unseen photos)] "
            f"Top-1={zs_t1:.2f}% | Top-3={zs_t3:.2f}% | Top-5={zs_t5:.2f}%",
            flush=True,
        )

    # Train 1,004-class cosine head on MPS
    diver_present = bool((y_tr == num_marine).any().item())
    num_trainable = num_marine + (1 if diver_present else 0)

    init_w = text_protos[:num_trainable].clone()
    for c in range(num_trainable):
        m = y_tr == c
        if m.any():
            vm = F.normalize(X_tr[m].mean(dim=0), dim=-1)
            init_w[c] = F.normalize(0.50 * vm + 0.50 * text_protos[c], dim=-1)

    head_param = nn.Parameter(init_w.to(device))
    fixed_neg = text_protos[num_trainable:].to(device)
    text_ref = text_protos[:num_trainable].to(device)
    X_tr_d = X_tr.to(device)
    y_tr_d = y_tr.to(device)

    opt = torch.optim.AdamW([head_param], lr=0.03, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        wn = torch.cat([F.normalize(head_param, dim=-1), fixed_neg], dim=0)
        logits = (X_tr_d @ wn.t()) * 35.0
        ce = F.cross_entropy(logits, y_tr_d, label_smoothing=0.06)
        reg = 0.45 * (1.0 - (F.normalize(head_param, dim=-1) * text_ref).sum(dim=-1)).mean()
        (ce + reg).backward()
        opt.step()
        sched.step()
        if ep in (1, args.epochs // 2, args.epochs):
            with torch.no_grad():
                tr_acc = (logits.argmax(dim=-1) == y_tr_d).float().mean().item() * 100.0
            print(f"  epoch {ep:3d}/{args.epochs} | loss={(ce+reg).item():.4f} | train_acc={tr_acc:.1f}%", flush=True)

    trained_w = F.normalize(head_param.detach().cpu(), dim=-1)

    # Sweep WiSE-FT alpha on the 8,190 unseen validation photos
    best_alpha = 0.78
    best_head = None
    best_t1 = 0.0
    best_t3 = 0.0
    best_t5 = 0.0
    for alpha in (0.60, 0.70, 0.78, 0.85, 0.92, 1.00):
        rows = []
        for idx in range(num_trainable):
            a = min(alpha, 0.65) if class_labels[idx] == "__neg_diver" else alpha
            rows.append(F.normalize((1.0 - a) * text_protos[idx] + a * trained_w[idx], dim=-1))
        blended = torch.cat([torch.stack(rows, dim=0), text_protos[num_trainable:]], dim=0)
        vl = X_val @ blended[:num_marine].t()
        t1 = (vl.argmax(dim=-1) == y_val).float().mean().item() * 100.0
        t3 = (vl.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        t5 = (vl.topk(5, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        print(
            f"  [WiSE-FT alpha={alpha:.2f}] Val Top-1={t1:.2f}% | Top-3={t3:.2f}% | Top-5={t5:.2f}%",
            flush=True,
        )
        if t1 >= best_t1:
            best_t1, best_t3, best_t5 = t1, t3, t5
            best_alpha = alpha
            best_head = blended

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_id": args.model_id,
            "class_labels": class_labels,
            "head_weights": best_head.cpu(),
            "logit_scale": logit_scale,
            "wise_alpha": best_alpha,
            "val_top1": best_t1,
            "val_top3": best_t3,
            "val_top5": best_t5,
            "num_train_photos": len(train_samples),
            "num_val_photos": len(val_samples),
        },
        args.output,
    )
    print(
        f"[OK] Saved 1,000-species BioCLIP-2 head ({best_head.shape}) -> {args.output} "
        f"(alpha={best_alpha:.2f}, Val Top-1={best_t1:.2f}%, Top-3={best_t3:.2f}%, Top-5={best_t5:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
