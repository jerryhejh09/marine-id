#!/usr/bin/env python3
"""
Marine ID — BioCLIP Few-Shot Cosine Linear Probe Trainer (`train_fewshot_head.py`)

1. Downloads ~20 research-grade iNaturalist photos per marine species (strictly
   excluding any observation/photo URLs used in `/tmp/MarineIDBenchmark` so the
   held-out benchmark remains leak-free).
2. Extracts frozen BioCLIP ViT-B/16 image embeddings with underwater augmentations
   (original, horizontal flip, tighter center crop, and simulated underwater blue cast).
3. Trains an L2-regularized cosine classification head initialized from BioCLIP's
   zero-shot text prototypes (WiSE-FT / Tip-Adapter style), preserving the 4 negative
   background anchors while adapting marine classes to real underwater photography.
4. Saves the `[N_classes, 512]` head tensor (`bioclip_fewshot_head.pt`, ~67 KB) for
   `export_coreml.py --mode bioclip --head-weights ...`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

DEFAULT_SPECIES_JSON = REPO_ROOT / "data" / "marine_species.json"
DEFAULT_TRAIN_DIR = Path("/tmp/MarineIDTrainData")
DEFAULT_HEAD_OUT = REPO_ROOT / "models" / "weights" / "bioclip_fewshot_head.pt"

# Photo IDs already used in `/tmp/MarineIDBenchmark` (strictly excluded from training!)
HELD_OUT_PHOTO_IDS = {
    "771370960",
    "770161093",
    "771416451",
    "752106084",
    "771389937",
    "770993740",
    "771196786",
    "771337952",
}


def _http_get_bytes(url: str, timeout: int = 25) -> bytes:
    """Fetches a URL via curl with IPv4 + gzip compression + hard wall-clock timeout."""
    proc = subprocess.run(
        [
            "curl",
            "-4",
            "--compressed",
            "-sS",
            "-L",
            "--fail",
            "--connect-timeout",
            "10",
            "--max-time",
            str(timeout),
            "-A",
            "MarineID-FewShotTrainer/1.0",
            url,
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl exit {proc.returncode}: {err}")
    return proc.stdout


def collect_species_image_urls(
    species_entry: dict,
    out_dir: Path,
    target_count: int = 30,
) -> tuple[str, int, list[tuple[Path, str]]]:
    import time

    sid = species_entry["id"]
    sci_name = species_entry["scientificName"]
    taxon_id = species_entry.get("inatTaxonId")
    sp_dir = out_dir / sid
    sp_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(sp_dir.glob("*.jpg"))
    if len(existing) >= target_count:
        return sid, len(existing), []

    needed = target_count - len(existing)
    query_variants = []
    if taxon_id:
        query_variants.append(f"taxon_id={taxon_id}")
    query_variants.append(f"taxon_name={urllib.parse.quote(sci_name)}")

    payload = None
    for q_idx, query_param in enumerate(query_variants):
        url = (
            "https://api.inaturalist.org/v1/observations?"
            f"{query_param}&quality_grade=research&photos=true&per_page=35"
        )
        for attempt in range(2):
            try:
                candidate = json.loads(_http_get_bytes(url, timeout=25))
                if candidate.get("results"):
                    payload = candidate
                    break
            except Exception as exc:
                if "422" in str(exc):
                    break  # Try taxon_name fallback immediately
                if attempt == 0:
                    time.sleep(1.0)
                elif q_idx == len(query_variants) - 1:
                    print(f"[WARN] Failed iNat query for {sid} ({sci_name}): {exc}", flush=True)
        if payload and len(payload.get("results", [])) >= min(needed, 10):
            break

    tasks: list[tuple[Path, str]] = []
    for obs in (payload or {}).get("results", []):
        if len(tasks) >= needed:
            break
        photos = obs.get("photos", [])
        if not photos:
            continue
        photo_id = str(photos[0].get("id", ""))
        if photo_id in HELD_OUT_PHOTO_IDS:
            continue
        img_url = photos[0].get("url", "").replace("square", "small")
        if not img_url:
            continue
        dst = sp_dir / f"{photo_id or len(tasks)}.jpg"
        if dst.exists():
            continue
        tasks.append((dst, img_url))

    return sid, len(existing), tasks


def _download_one_image(dst: Path, img_url: str) -> bool:
    try:
        img_bytes = _http_get_bytes(img_url, timeout=10)
        if len(img_bytes) > 2_000:
            dst.write_bytes(img_bytes)
            return True
    except Exception:
        return False
    return False


def download_diver_negative_photos(out_dir: Path, target_count: int = 15) -> int:
    """Downloads real underwater scuba diver / photographer photos from Wikimedia Commons for `__neg_diver`."""
    diver_dir = out_dir / "__neg_diver"
    diver_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(diver_dir.glob("*.jpg"))
    if len(existing) >= target_count:
        return len(existing)

    search_queries = [
        "scuba diver underwater photographer filetype:bitmap",
        "scuba diver coral reef underwater filetype:bitmap",
    ]
    count = len(existing)
    seen_urls: set[str] = set()
    for q in search_queries:
        if count >= target_count:
            break
        url = (
            "https://commons.wikimedia.org/w/api.php?"
            "action=query&generator=search&gsrnamespace=6&gsrlimit=25"
            f"&gsrsearch={urllib.parse.quote(q)}"
            "&prop=imageinfo&iiprop=url&iiurlwidth=640&format=json"
        )
        try:
            payload = json.loads(_http_get_bytes(url, timeout=15))
        except Exception as exc:
            print(f"[WARN] Wikimedia diver query failed: {exc}", flush=True)
            continue
        pages = payload.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if count >= target_count:
                break
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            thumb_url = infos[0].get("thumburl") or infos[0].get("url", "")
            if not thumb_url or thumb_url in seen_urls:
                continue
            if not any(ext in thumb_url.lower() for ext in (".jpg", ".jpeg", ".png")):
                continue
            seen_urls.add(thumb_url)
            dst = diver_dir / f"diver_{page_id}.jpg"
            if dst.exists():
                continue
            try:
                img_bytes = _http_get_bytes(thumb_url, timeout=12)
                if len(img_bytes) > 5_000:
                    dst.write_bytes(img_bytes)
                    count += 1
            except Exception:
                continue
    # Fallback: iNaturalist Homo sapiens observations tagged with scuba / diving
    if count < target_count:
        inat_diver_urls = [
            "https://api.inaturalist.org/v1/observations?taxon_id=43584&q=scuba&photos=true&per_page=30",
            "https://api.inaturalist.org/v1/observations?taxon_id=43584&q=underwater&photos=true&per_page=30",
        ]
        for url in inat_diver_urls:
            if count >= target_count:
                break
            try:
                payload = json.loads(_http_get_bytes(url, timeout=25))
            except Exception as exc:
                print(f"[WARN] iNaturalist diver query failed: {exc}", flush=True)
                continue
            for obs in payload.get("results", []):
                if count >= target_count:
                    break
                photos = obs.get("photos", [])
                if not photos:
                    continue
                photo_id = str(photos[0].get("id", ""))
                if photo_id in HELD_OUT_PHOTO_IDS:
                    continue
                img_url = photos[0].get("url", "").replace("square", "small")
                if not img_url or img_url in seen_urls:
                    continue
                seen_urls.add(img_url)
                dst = diver_dir / f"diver_inat_{photo_id}.jpg"
                if dst.exists():
                    continue
                if _download_one_image(dst, img_url):
                    count += 1
    return count


def fetch_dataset(
    species_json: Path,
    train_dir: Path,
    per_species: int = 30,
    diver_negatives: int = 15,
) -> None:
    import time
    import export_coreml

    entries = export_coreml.load_species_entries(species_json)
    train_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Querying iNaturalist API sequentially by taxon_id for {len(entries)} species...", flush=True)
    all_download_tasks: list[tuple[Path, str]] = []
    for e in entries:
        sid, existing_cnt, tasks = collect_species_image_urls(e, train_dir, per_species)
        all_download_tasks.extend(tasks)
        print(f"  - {sid:30s}: {existing_cnt} cached + {len(tasks)} queued", flush=True)
        if tasks:
            time.sleep(0.25)

    if all_download_tasks:
        print(f"[INFO] Downloading {len(all_download_tasks)} CDN images in parallel...", flush=True)
        ok_cnt = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_download_one_image, dst, u) for dst, u in all_download_tasks]
            for fut in as_completed(futs):
                if fut.result():
                    ok_cnt += 1
        print(f"[OK] Downloaded {ok_cnt}/{len(all_download_tasks)} species images.", flush=True)

    if diver_negatives > 0:
        diver_cnt = download_diver_negative_photos(train_dir, target_count=diver_negatives)
        print(f"  - {'__neg_diver (Wikimedia)':30s}: {diver_cnt} photos", flush=True)

    total = sum(1 for _ in train_dir.rglob("*.jpg"))
    print(f"[OK] Total training photos ready in {train_dir}: {total}", flush=True)


def simulate_underwater_blue_cast(img):
    """Applies mild depth-attenuated red absorption so classifier generalizes to unstrobed blue dive photos."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(img, dtype=np.float32)
    arr[:, :, 0] *= 0.62  # Red absorbed at depth
    arr[:, :, 1] *= 0.94  # Green slightly reduced
    arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.08, 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8))


def make_augmented_views(img):
    """Returns 4 views: original, horizontal flip, tighter 70% center crop, and blue-cast underwater view."""
    from PIL import ImageOps

    w, h = img.size
    views = [img, ImageOps.mirror(img)]
    # Tighter 70% center crop (mimics close-up head/body SAM 2 crops like Moray Eel portraits)
    c70 = img.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)))
    views.append(c70)
    views.append(simulate_underwater_blue_cast(img))
    return views


def train_head(
    species_json: Path,
    train_dir: Path,
    output_path: Path,
    epochs: int = 80,
    lr: float = 0.025,
    anchor_reg: float = 0.85,
    wise_alpha: float = 0.78,
    wise_alpha_neg: float = 0.65,
) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    import open_clip
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import export_coreml

    class_labels, prompt_groups = export_coreml.build_bioclip_prompt_ensemble(species_json)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(class_labels)}
    num_marine = len(class_labels) - len(export_coreml.NEGATIVE_BACKGROUND_ANCHORS)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[INFO] Loading BioCLIP ViT-B/16 on {device} for {len(class_labels)} classes ({num_marine} marine + 4 negative)...", flush=True)
    clip_model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    clip_model = clip_model.to(device).eval()

    # 1. Precompute normalized zero-shot text prototypes [N_classes, 512]
    with torch.no_grad():
        per_class = []
        for group in prompt_groups:
            tf = F.normalize(clip_model.encode_text(tokenizer(group).to(device)), dim=-1)
            per_class.append(F.normalize(tf.mean(dim=0, keepdim=True), dim=-1).cpu())
        text_prototypes = torch.cat(per_class, dim=0)  # [N_classes, 512]
        logit_scale = float(clip_model.logit_scale.exp().item())

    # 2. Extract (or load cached) frozen image embeddings for all downloaded photos
    cache_path = train_dir / "bioclip_features_cache.pt"
    trainable_labels = list(class_labels[:num_marine])
    if (train_dir / "__neg_diver").exists() and any((train_dir / "__neg_diver").glob("*.jpg")):
        trainable_labels.append("__neg_diver")

    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("trainable_labels") == trainable_labels and "is_val" in cached:
            X = cached["X"]
            y = cached["y"]
            is_val = cached["is_val"]
            per_class_img_means = cached["per_class_img_means"]
            print(f"[INFO] Loaded cached BioCLIP visual features ({X.shape[0]} vectors) from {cache_path}", flush=True)
        else:
            cached = None
    else:
        cached = None

    if cached is None:
        all_feats = []
        all_targets = []
        all_is_val = []
        per_class_img_means = {}
        print("[INFO] Extracting frozen BioCLIP visual features (with flip, tight-crop, and blue-cast augmentations)...", flush=True)
        with torch.no_grad():
            for cls_i, sid in enumerate(trainable_labels, start=1):
                sp_dir = train_dir / sid
                paths = sorted(sp_dir.glob("*.jpg"))
                if not paths:
                    print(f"[WARN] No training images for {sid}; will rely on zero-shot text prototype", flush=True)
                    continue
                # Hold out 20% of original photos (unaugmented original view) for clean multi-class validation
                val_cut = max(1, len(paths) // 5) if len(paths) >= 5 else 0
                batch_tensors = []
                batch_is_val = []
                for p_idx, p in enumerate(paths):
                    try:
                        im = Image.open(p).convert("RGB")
                    except Exception:
                        continue
                    in_val = p_idx < val_cut
                    views = [im] if in_val else make_augmented_views(im)
                    for view in views:
                        batch_tensors.append(preprocess(view))
                        batch_is_val.append(in_val)
                if not batch_tensors:
                    continue
                sp_feats = []
                for i in range(0, len(batch_tensors), 64):
                    xb = torch.stack(batch_tensors[i : i + 64], dim=0).to(device)
                    fb = F.normalize(clip_model.encode_image(xb), dim=-1).cpu()
                    sp_feats.append(fb)
                sp_feats_cat = torch.cat(sp_feats, dim=0)
                per_class_img_means[sid] = F.normalize(sp_feats_cat.mean(dim=0, keepdim=True), dim=-1)
                all_feats.append(sp_feats_cat)
                all_targets.append(torch.full((sp_feats_cat.shape[0],), label_to_idx[sid], dtype=torch.long))
                all_is_val.append(torch.tensor(batch_is_val, dtype=torch.bool))
                if cls_i % 25 == 0 or cls_i == len(trainable_labels):
                    print(f"  [feat {cls_i:3d}/{len(trainable_labels)}] {sid}", flush=True)

        X = torch.cat(all_feats, dim=0)  # [M, 512]
        y = torch.cat(all_targets, dim=0)  # [M]
        is_val = torch.cat(all_is_val, dim=0)  # [M]
        torch.save(
            {
                "trainable_labels": trainable_labels,
                "X": X.cpu(),
                "y": y.cpu(),
                "is_val": is_val.cpu(),
                "per_class_img_means": per_class_img_means,
            },
            cache_path,
        )
        print(f"[INFO] Extracted & cached {X.shape[0]} visual feature vectors across {len(per_class_img_means)} classes.", flush=True)

    # 2b. Quick 80/20 held-out validation benchmark (Zero-Shot vs Few-Shot WiSE-FT)
    val_mask = is_val & (y < num_marine)
    train_mask = ~is_val
    if val_mask.sum() > 20:
        X_val, y_val = X[val_mask], y[val_mask]
        X_tr, y_tr = X[train_mask], y[train_mask]
        with torch.no_grad():
            zs_logits = X_val @ text_prototypes[:num_marine].t()
            zs_top1 = (zs_logits.argmax(dim=-1) == y_val).float().mean().item() * 100.0
            zs_top3 = (zs_logits.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0

        num_trainable_rows = num_marine + (1 if "__neg_diver" in per_class_img_means else 0)
        val_init = text_prototypes[:num_trainable_rows].clone()
        val_w = nn.Parameter(val_init)
        val_fixed_neg = text_prototypes[num_trainable_rows:].clone().detach()
        val_ref = text_prototypes[:num_trainable_rows].clone().detach()
        val_opt = torch.optim.AdamW([val_w], lr=lr, weight_decay=2e-3)
        val_sched = torch.optim.lr_scheduler.CosineAnnealingLR(val_opt, T_max=epochs)
        for _ in range(epochs):
            val_opt.zero_grad()
            wn = torch.cat([F.normalize(val_w, dim=-1), val_fixed_neg], dim=0)
            ce = F.cross_entropy((X_tr @ wn.t()) * 35.0, y_tr, label_smoothing=0.10)
            reg = anchor_reg * (1.0 - (F.normalize(val_w, dim=-1) * val_ref).sum(dim=-1)).mean()
            (ce + reg).backward()
            val_opt.step()
            val_sched.step()
        with torch.no_grad():
            tw = F.normalize(val_w.detach(), dim=-1)
            blended_val = torch.stack([
                F.normalize((1.0 - wise_alpha) * text_prototypes[i] + wise_alpha * tw[i], dim=-1)
                for i in range(num_marine)
            ], dim=0)
            fs_logits = X_val @ blended_val.t()
            fs_top1 = (fs_logits.argmax(dim=-1) == y_val).float().mean().item() * 100.0
            fs_top3 = (fs_logits.topk(3, dim=-1).indices == y_val.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        print(
            f"[VAL {int(val_mask.sum())} unseen photos across {num_marine} species] "
            f"Zero-Shot Top-1={zs_top1:.1f}% (Top-3={zs_top3:.1f}%)  -->  "
            f"WiSE-FT Top-1={fs_top1:.1f}% (Top-3={fs_top3:.1f}%)",
            flush=True,
        )

    # 3. Initialize trainable class weights as balanced blend of visual + text prototypes.
    init_weights = text_prototypes.clone()
    for sid, mean_vec in per_class_img_means.items():
        idx = label_to_idx[sid]
        v_weight = 0.35 if sid == "__neg_diver" else 0.50
        init_weights[idx] = F.normalize(v_weight * mean_vec[0] + (1.0 - v_weight) * text_prototypes[idx], dim=-1)

    # Optimize marine classes + __neg_diver (if visual diver negatives were collected); keep remaining negative anchors fixed.
    num_trainable_rows = num_marine + (1 if "__neg_diver" in per_class_img_means else 0)
    trainable_w = nn.Parameter(init_weights[:num_trainable_rows].clone())
    fixed_neg_w = text_prototypes[num_trainable_rows:].clone().detach()
    text_ref = text_prototypes[:num_trainable_rows].clone().detach()

    optimizer = torch.optim.AdamW([trainable_w], lr=lr, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_scale = 35.0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        w_norm = torch.cat([F.normalize(trainable_w, dim=-1), fixed_neg_w], dim=0)
        logits = (X @ w_norm.t()) * train_scale
        ce_loss = F.cross_entropy(logits, y, label_smoothing=0.10)
        reg_loss = anchor_reg * (1.0 - (F.normalize(trainable_w, dim=-1) * text_ref).sum(dim=-1)).mean()
        loss = ce_loss + reg_loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch in (1, epochs // 2, epochs):
            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == y).float().mean().item() * 100.0
            print(f"  epoch {epoch:3d}/{epochs} | loss={loss.item():.4f} (ce={ce_loss.item():.4f}, reg={reg_loss.item():.4f}) | train_acc={acc:.1f}%")

    # 4. WiSE-FT weight-space interpolation between zero-shot BioCLIP text prototypes and few-shot trained head.
    # Preserves BioCLIP's broad taxonomic zero-shot generalization (e.g. Indo-Pacific coral/nudibranch morphs)
    # while injecting real underwater visual calibration and diver negative separation.
    trained_norm = F.normalize(trainable_w.detach(), dim=-1)
    blended_rows = []
    for idx in range(num_trainable_rows):
        alpha = wise_alpha_neg if class_labels[idx] == "__neg_diver" else wise_alpha
        blended = F.normalize((1.0 - alpha) * text_prototypes[idx] + alpha * trained_norm[idx], dim=-1)
        blended_rows.append(blended.unsqueeze(0))
    final_weights = torch.cat(blended_rows + [fixed_neg_w], dim=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "class_labels": class_labels,
            "head_weights": final_weights.cpu(),
            "logit_scale": logit_scale,
            "num_training_vectors": int(X.shape[0]),
        },
        output_path,
    )
    print(f"[OK] Saved few-shot BioCLIP cosine head ({final_weights.shape}) to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BioCLIP Few-Shot Cosine Head from iNaturalist")
    parser.add_argument("--species-json", type=Path, default=DEFAULT_SPECIES_JSON)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_HEAD_OUT)
    parser.add_argument("--per-species", type=int, default=30)
    parser.add_argument("--diver-negatives", type=int, default=15)
    parser.add_argument("--wise-alpha", type=float, default=0.78)
    parser.add_argument("--wise-alpha-neg", type=float, default=0.65)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        fetch_dataset(args.species_json, args.train_dir, per_species=args.per_species, diver_negatives=args.diver_negatives)
    if not args.download_only:
        train_head(
            args.species_json,
            args.train_dir,
            args.output,
            wise_alpha=args.wise_alpha,
            wise_alpha_neg=args.wise_alpha_neg,
        )


if __name__ == "__main__":
    main()
