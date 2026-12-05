#!/usr/bin/env python3
"""
Fetch and compile Apple's CoreML SAM 2 Tiny (`apple/coreml-sam2-tiny`)
components into `models/weights/` and `ios/MarineID/Resources/`.

Usage:
  python3 models/scripts/fetch_sam2_tiny.py --dry-run
  python3 models/scripts/fetch_sam2_tiny.py
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "models" / "weights"
DEFAULT_IOS_RESOURCES_DIR = REPO_ROOT / "ios" / "MarineID" / "Resources"
DEFAULT_HF_REPO = "apple/coreml-sam2-tiny"

SAM2_TINY_COMPONENT_NAMES = [
    "SAM2TinyImageEncoder",
    "SAM2TinyPromptEncoder",
    "SAM2TinyMaskDecoder",
]


@dataclass(frozen=True)
class SAM2ComponentPlan:
    name: str
    package_filename: str
    compiled_dir_name: str
    ios_target_dir: Path


@dataclass(frozen=True)
class SAM2FetchPlan:
    hf_repo: str
    output_dir: Path
    ios_resources_dir: Path
    components: list[SAM2ComponentPlan]


def build_fetch_plan(
    output_dir: Path = DEFAULT_WEIGHTS_DIR,
    ios_resources_dir: Path = DEFAULT_IOS_RESOURCES_DIR,
    hf_repo: str = DEFAULT_HF_REPO,
) -> SAM2FetchPlan:
    components = [
        SAM2ComponentPlan(
            name=name,
            package_filename=f"{name}.mlpackage",
            compiled_dir_name=f"{name}.mlmodelc",
            ios_target_dir=ios_resources_dir / f"{name}.mlmodelc",
        )
        for name in SAM2_TINY_COMPONENT_NAMES
    ]
    return SAM2FetchPlan(
        hf_repo=hf_repo,
        output_dir=output_dir,
        ios_resources_dir=ios_resources_dir,
        components=components,
    )


def patch_mask_decoder_package(src_pkg: Path, work_dir: Path) -> Path:
    """
    Fixes two upstream MIL defects in apple/coreml-sam2-tiny SAM2TinyMaskDecoder:
      1. Adds dynamic token length shapeRange [1..1, 1..17, 256..256] to `sparse_embedding`
         so 2-point box prompts ([1, 3, 256]) match the model input specification.
      2. Removes redundant `output_shape` inputs on `conv_transpose` ops, which otherwise
         cause E5RT shape-propagation exceptions and all-zero `low_res_masks` on iOS Simulator CPU.
    """
    import coremltools as ct

    model = ct.models.MLModel(str(src_pkg), skip_model_load=True)
    spec = model.get_spec()

    for inp in spec.description.input:
        if inp.name == "sparse_embedding":
            sr = inp.type.multiArrayType.shapeRange
            del sr.sizeRanges[:]
            for lb, ub in [(1, 1), (1, 17), (256, 256)]:
                r = sr.sizeRanges.add()
                r.lowerBound = lb
                r.upperBound = ub

    fn = spec.mlProgram.functions["main"]
    for op in fn.block_specializations[fn.opset].operations:
        if op.type == "conv_transpose" and "output_shape" in op.inputs:
            del op.inputs["output_shape"]

    patched_pkg = work_dir / f"{src_pkg.stem}.mlpackage"
    if patched_pkg.exists():
        shutil.rmtree(patched_pkg)
    weights_dir = src_pkg / "Data" / "com.apple.CoreML" / "weights"
    ct.models.utils.save_spec(spec, str(patched_pkg), weights_dir=str(weights_dir))
    return patched_pkg


def fetch_and_compile(plan: SAM2FetchPlan, dry_run: bool = False, local_only: bool = False) -> None:
    if dry_run:
        print(f"[DRY-RUN] HuggingFace repo: {plan.hf_repo}")
        for comp in plan.components:
            print(f"  - {comp.package_filename} -> {comp.ios_target_dir}")
        return

    plan.output_dir.mkdir(parents=True, exist_ok=True)
    plan.ios_resources_dir.mkdir(parents=True, exist_ok=True)
    local_snapshot = plan.output_dir / "sam2_tiny_snapshot"

    if not local_only:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            print(
                f"[ERROR] Missing huggingface_hub dependency: {exc}\n"
                "Install via: pip install huggingface_hub",
                file=sys.stderr,
            )
            sys.exit(1)

        print(f"[INFO] Downloading {plan.hf_repo} snapshot...")
        local_snapshot = Path(
            snapshot_download(
                repo_id=plan.hf_repo,
                local_dir=str(local_snapshot),
            )
        )

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_work = Path(tmpdir)
        for comp in plan.components:
            matches = sorted(
                p
                for p in local_snapshot.rglob(f"{comp.name}*.mlpackage")
                if ".cache" not in p.parts and (p / "Manifest.json").exists()
            )
            if not matches:
                print(
                    f"[ERROR] Missing required SAM 2 Tiny component {comp.package_filename} in {local_snapshot}",
                    file=sys.stderr,
                )
                sys.exit(1)
            pkg_path = matches[0]
            if comp.name == "SAM2TinyMaskDecoder":
                pkg_path = patch_mask_decoder_package(pkg_path, tmp_work)
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(plan.output_dir)],
                check=True,
            )
            compiled_src = plan.output_dir / f"{pkg_path.stem}.mlmodelc"
            if comp.ios_target_dir.exists():
                shutil.rmtree(comp.ios_target_dir)
            shutil.copytree(compiled_src, comp.ios_target_dir)
            print(f"[OK] Compiled & synced {pkg_path.stem}.mlmodelc -> {comp.ios_target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and compile apple/coreml-sam2-tiny for Marine ID")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--ios-resources-dir", type=Path, default=DEFAULT_IOS_RESOURCES_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Print fetch & compile plan without network download")
    parser.add_argument("--local-only", action="store_true", help="Compile from existing sam2_tiny_snapshot without network")
    args = parser.parse_args()

    plan = build_fetch_plan(
        output_dir=args.output_dir,
        ios_resources_dir=args.ios_resources_dir,
        hf_repo=args.hf_repo,
    )
    fetch_and_compile(plan, dry_run=args.dry_run, local_only=args.local_only)


if __name__ == "__main__":
    main()
