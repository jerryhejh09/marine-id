#!/usr/bin/env python3
"""
Marine ID — Standalone Zero-Dependency VPS Dataset Fetcher (`vps_fetch_dataset.py`)

Runs on any Linux/macOS VPS with only Python 3 + `curl` (no PyTorch, no pip).
1. Reads `marine_species.json` (200 species).
2. Resolves exact `inatTaxonId` via iNaturalist Taxa API when missing, saving
   `resolved_taxon_ids.json` for syncing back into the repo.
3. Sequentially queries iNaturalist Research-Grade observations per species
   (with `--compressed` gzip and polite rate limiting), strictly excluding all
   held-out benchmark photo IDs.
4. Concurrently downloads up to `--per-species` (default 30) `small` (240px)
   photos per species + `--diver-negatives` (default 25) underwater scuba diver
   negative photos into `--out-dir` (fully resumable).
5. Packs the resulting dataset + manifest into `--archive` (`marine_train_200.tar.gz`).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import urllib.parse

try:
    from PIL import Image as _PILImage
except Exception:
    _PILImage = None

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


def http_get_bytes(url: str, timeout: int = 25) -> bytes:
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
            "MarineID-VPSFetcher/2.0 (https://github.com/jerryhejh09/marine-id)",
            url,
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl exit {proc.returncode}: {err}")
    return proc.stdout


def resolve_inat_taxon_id(sci_name: str) -> int:
    """Looks up exact species taxon_id on iNaturalist."""
    url = (
        "https://api.inaturalist.org/v1/taxa?"
        f"q={urllib.parse.quote(sci_name)}&rank=species&per_page=5"
    )
    try:
        payload = json.loads(http_get_bytes(url, timeout=20))
    except Exception:
        return 0
    results = payload.get("results", [])
    sci_lower = sci_name.strip().lower()
    for r in results:
        if r.get("name", "").strip().lower() == sci_lower:
            return int(r.get("id", 0))
    if results:
        return int(results[0].get("id", 0))
    return 0


def collect_species_tasks(
    entry: dict,
    out_dir: Path,
    per_species: int,
    resolved_ids: dict[str, int],
) -> tuple[str, int, list[tuple[Path, str]]]:
    sid = entry["id"]
    sci_name = entry["scientificName"]
    taxon_id = int(entry.get("inatTaxonId") or resolved_ids.get(sid) or 0)

    sp_dir = out_dir / sid
    sp_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(sp_dir.glob("*.jpg"))
    if len(existing) >= per_species:
        if taxon_id:
            resolved_ids[sid] = taxon_id
        return sid, len(existing), []

    if taxon_id == 0:
        taxon_id = resolve_inat_taxon_id(sci_name)
        if taxon_id:
            resolved_ids[sid] = taxon_id
        time.sleep(0.2)

    needed = per_species - len(existing)
    # Prefer research grade first; fall back to any verifiable photo, then genus-level for rare corals
    query_variants = []
    if taxon_id:
        query_variants.append((f"taxon_id={taxon_id}", "quality_grade=research&"))
        query_variants.append((f"taxon_id={taxon_id}", ""))
    query_variants.append((f"taxon_name={urllib.parse.quote(sci_name)}", "quality_grade=research&"))
    genus_name = sci_name.split()[0] if sci_name else ""
    if genus_name:
        query_variants.append((f"taxon_name={urllib.parse.quote(genus_name)}", "quality_grade=research&"))

    tasks: list[tuple[Path, str]] = []
    seen_ids = {p.stem for p in existing}
    img_size = "medium"

    for q_idx, (q_param, grade_param) in enumerate(query_variants):
        if len(tasks) >= needed:
            break
        per_page = min(100, max(45, needed - len(tasks) + 15))
        url = (
            "https://api.inaturalist.org/v1/observations?"
            f"{q_param}&{grade_param}photos=true&per_page={per_page}"
        )
        payload = None
        for attempt in range(2):
            try:
                cand = json.loads(http_get_bytes(url, timeout=30))
                if cand.get("results"):
                    payload = cand
                    break
            except Exception as exc:
                if "422" in str(exc):
                    break
                if attempt == 0:
                    time.sleep(1.5)
                elif q_idx == len(query_variants) - 1:
                    print(f"[WARN] Failed iNat query for {sid} ({sci_name}): {exc}", flush=True)
        for obs in (payload or {}).get("results", []):
            if len(tasks) >= needed:
                break
            photos = obs.get("photos", [])
            if not photos:
                continue
            photo_id = str(photos[0].get("id", ""))
            if not photo_id or photo_id in HELD_OUT_PHOTO_IDS or photo_id in seen_ids:
                continue
            img_url = photos[0].get("url", "").replace("square", img_size)
            if not img_url:
                continue
            seen_ids.add(photo_id)
            tasks.append((sp_dir / f"{photo_id}.jpg", img_url))
        # Only fall back to genus-level if species-level yielded fewer than 15 photos
        if q_idx == 2 and (len(existing) + len(tasks)) >= 15:
            break

    return sid, len(existing), tasks


def download_one(dst: Path, url: str) -> bool:
    for attempt in range(2):
        try:
            data = http_get_bytes(url, timeout=15)
            if len(data) > 2_000:
                if _PILImage is not None:
                    try:
                        im = _PILImage.open(io.BytesIO(data)).convert("RGB")
                        im.thumbnail((288, 288), _PILImage.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=80, optimize=True)
                        data = buf.getvalue()
                    except Exception:
                        pass
                dst.write_bytes(data)
                return True
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return False


def fetch_diver_negatives(out_dir: Path, target_count: int = 25) -> int:
    diver_dir = out_dir / "__neg_diver"
    diver_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(diver_dir.glob("*.jpg"))
    count = len(existing)
    if count >= target_count:
        return count

    seen_urls: set[str] = set()
    # 1. Wikimedia Commons scuba diver / underwater photographer photos
    wiki_queries = [
        "scuba diver underwater photographer filetype:bitmap",
        "scuba diver coral reef underwater filetype:bitmap",
    ]
    for q in wiki_queries:
        if count >= target_count:
            break
        url = (
            "https://commons.wikimedia.org/w/api.php?"
            "action=query&generator=search&gsrnamespace=6&gsrlimit=25"
            f"&gsrsearch={urllib.parse.quote(q)}"
            "&prop=imageinfo&iiprop=url&iiurlwidth=640&format=json"
        )
        try:
            payload = json.loads(http_get_bytes(url, timeout=20))
        except Exception as exc:
            print(f"[WARN] Wikimedia diver query failed: {exc}", flush=True)
            continue
        for page_id, page in payload.get("query", {}).get("pages", {}).items():
            if count >= target_count:
                break
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            thumb = infos[0].get("thumburl") or infos[0].get("url", "")
            if not thumb or thumb in seen_urls:
                continue
            if not any(ext in thumb.lower() for ext in (".jpg", ".jpeg", ".png")):
                continue
            seen_urls.add(thumb)
            dst = diver_dir / f"diver_wiki_{page_id}.jpg"
            if dst.exists():
                continue
            if download_one(dst, thumb):
                count += 1

    # 2. iNaturalist fallback for scuba / underwater divers
    if count < target_count:
        for url in (
            "https://api.inaturalist.org/v1/observations?taxon_id=43584&q=scuba&photos=true&per_page=35",
            "https://api.inaturalist.org/v1/observations?taxon_id=43584&q=underwater&photos=true&per_page=35",
        ):
            if count >= target_count:
                break
            try:
                payload = json.loads(http_get_bytes(url, timeout=25))
            except Exception as exc:
                print(f"[WARN] iNat diver fallback failed: {exc}", flush=True)
                continue
            for obs in payload.get("results", []):
                if count >= target_count:
                    break
                photos = obs.get("photos", [])
                if not photos:
                    continue
                pid = str(photos[0].get("id", ""))
                if not pid or pid in HELD_OUT_PHOTO_IDS:
                    continue
                img_url = photos[0].get("url", "").replace("square", "small")
                if not img_url or img_url in seen_urls:
                    continue
                seen_urls.add(img_url)
                dst = diver_dir / f"diver_inat_{pid}.jpg"
                if dst.exists():
                    continue
                if download_one(dst, img_url):
                    count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone VPS Marine ID Dataset Fetcher")
    parser.add_argument("--species-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./marine_train_200"))
    parser.add_argument("--archive", type=Path, default=Path("./marine_train_200.tar.gz"))
    parser.add_argument("--per-species", type=int, default=30)
    parser.add_argument("--diver-negatives", type=int, default=25)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    catalog = json.loads(args.species_json.read_text(encoding="utf-8"))
    entries = catalog["species"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    resolved_path = args.out_dir / "resolved_taxon_ids.json"
    resolved_ids: dict[str, int] = (
        json.loads(resolved_path.read_text(encoding="utf-8")) if resolved_path.exists() else {}
    )

    print(
        f"[INFO] Starting VPS fetch for {len(entries)} species "
        f"(target={args.per_species}/species, workers={args.workers})...",
        flush=True,
    )
    t0 = time.time()

    # Process in chunks of 20 species so downloaded images are saved continuously
    chunk_size = 20
    total_downloaded = 0
    for start in range(0, len(entries), chunk_size):
        chunk = entries[start : start + chunk_size]
        chunk_tasks: list[tuple[Path, str]] = []
        for idx, entry in enumerate(chunk, start=start + 1):
            sid, existing_cnt, tasks = collect_species_tasks(
                entry, args.out_dir, args.per_species, resolved_ids
            )
            chunk_tasks.extend(tasks)
            print(
                f"  [{idx:3d}/{len(entries)}] {sid:32s}: {existing_cnt:2d} cached + {len(tasks):2d} queued",
                flush=True,
            )
            if tasks:
                time.sleep(0.25)

        resolved_path.write_text(json.dumps(resolved_ids, indent=2, sort_keys=True), encoding="utf-8")

        if chunk_tasks:
            ok = 0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(download_one, dst, u) for dst, u in chunk_tasks]
                for fut in as_completed(futs):
                    if fut.result():
                        ok += 1
            total_downloaded += ok
            print(
                f"[BATCH {start + 1}-{min(start + chunk_size, len(entries))}] "
                f"Downloaded {ok}/{len(chunk_tasks)} images (elapsed {time.time() - t0:.0f}s)",
                flush=True,
            )

    diver_cnt = fetch_diver_negatives(args.out_dir, target_count=args.diver_negatives)
    print(f"[OK] __neg_diver: {diver_cnt} photos", flush=True)

    # Build manifest summary
    counts: dict[str, int] = {}
    low_species: list[tuple[str, int]] = []
    for entry in entries:
        sid = entry["id"]
        c = len(list((args.out_dir / sid).glob("*.jpg")))
        counts[sid] = c
        if c < 10:
            low_species.append((sid, c))
    counts["__neg_diver"] = diver_cnt
    total_jpg = sum(counts.values())

    manifest = {
        "total_species": len(entries),
        "total_photos": total_jpg,
        "per_species_counts": counts,
        "low_count_species": low_species,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[OK] Dataset ready: {total_jpg} total photos across {len(entries)} species + __neg_diver "
        f"(low<10: {len(low_species)}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    if low_species:
        print("[WARN] Species with <10 photos:", low_species[:15], flush=True)

    # Create tar.gz archive (resized to max 288px JPEG q=80 if Pillow is available, or raw)
    print(f"[INFO] Archiving to {args.archive}...", flush=True)
    with tarfile.open(args.archive, "w:gz") as tar:
        tar.add(args.out_dir, arcname=args.out_dir.name)
    size_mb = args.archive.stat().st_size / (1024 * 1024)
    print(f"[DONE] Archive written: {args.archive} ({size_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
