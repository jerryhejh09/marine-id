#!/usr/bin/env python3
"""
Marine ID — Two-Tier Marine Taxon Catalog Builder (`build_catalog.py`)

Validates and builds the unified two-tier marine catalog (`data/marine_species.json`)
by merging curated Tier 1 species, Family ecological profiles, and optional Tier 2
iNaturalist marine taxa exports, then syncing into `ios/MarineID/Resources/marine_species.json`.

Usage:
  python3 models/scripts/build_catalog.py --validate-only
  python3 models/scripts/build_catalog.py --tier2-json path/to/inat_marine_tier2.json
"""

import argparse
import json
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "marine_species.json"
DEFAULT_IOS_CATALOG_PATH = REPO_ROOT / "ios" / "MarineID" / "Resources" / "marine_species.json"


def validate_catalog(catalog: dict) -> dict[str, int]:
    species_list = catalog.get("species", [])
    families = {f["familyName"]: f for f in catalog.get("families", [])}
    tier1_count = 0
    tier2_count = 0
    seen_ids: set[str] = set()

    for entry in species_list:
        taxon_id = entry["id"]
        if taxon_id in seen_ids:
            raise ValueError(f"Duplicate taxon id: {taxon_id}")
        seen_ids.add(taxon_id)

        tier = entry.get("tier", "tier1")
        if tier == "tier1":
            tier1_count += 1
        elif tier == "tier2":
            tier2_count += 1

        family_name = entry.get("taxonomy", {}).get("family")
        if tier == "tier2" and not entry.get("description") and family_name not in families:
            raise ValueError(
                f"Tier 2 Taxon {taxon_id} has no description and missing FamilyProfile for {family_name}"
            )

    return {
        "total_species": len(species_list),
        "tier1_count": tier1_count,
        "tier2_count": tier2_count,
        "family_profiles": len(families),
    }


def merge_tier2_taxa(catalog_path: Path, tier2_json_path: Path | None, ios_target_path: Path, validate_only: bool) -> dict[str, int]:
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    if tier2_json_path is not None:
        with open(tier2_json_path, "r", encoding="utf-8") as f:
            tier2_entries = json.load(f)
        existing_ids = {item["id"] for item in catalog["species"]}
        added = 0
        for item in tier2_entries:
            if item["id"] not in existing_ids:
                item.setdefault("rank", "species")
                item.setdefault("tier", "tier2")
                catalog["species"].append(item)
                existing_ids.add(item["id"])
                added += 1
        print(f"[OK] Merged {added} new Tier 2 Taxa from {tier2_json_path}")

    stats = validate_catalog(catalog)
    if not validate_only:
        with open(catalog_path, "w", encoding="utf-8") as f:
            json.dump(catalog, f, ensure_ascii=False, indent=2)
            f.write("\n")
        if ios_target_path.parent.exists():
            shutil.copy2(catalog_path, ios_target_path)
            print(f"[OK] Synced catalog to {ios_target_path}")

    print(
        f"[OK] Catalog validated: {stats['total_species']} species "
        f"({stats['tier1_count']} Tier 1, {stats['tier2_count']} Tier 2), "
        f"{stats['family_profiles']} FamilyProfiles"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate Marine ID two-tier Taxon catalog")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--ios-catalog", type=Path, default=DEFAULT_IOS_CATALOG_PATH)
    parser.add_argument("--tier2-json", type=Path, default=None)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    merge_tier2_taxa(args.catalog, args.tier2_json, args.ios_catalog, validate_only=args.validate_only)


if __name__ == "__main__":
    main()
