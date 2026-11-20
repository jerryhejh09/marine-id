#!/usr/bin/env python3
"""
Marine ID — iNaturalist to CoreML Export Pipeline (`export_coreml.py`)

This script converts a PyTorch / timm vision backbone trained on iNaturalist
(e.g., iNat2021 / EVA-02 / MobileNetV4 / ConvNeXt) into an Apple CoreML model
(`MarineSpeciesClassifier.mlpackage` or `.mlmodel`) ready to drop into the
iOS app (`ios/MarineID/Resources/`).

Usage:
  1. Generate or refresh the lightweight zero-dependency starter model:
     python3 models/scripts/export_coreml.py --mode starter

  2. Export a full PyTorch / timm checkpoint to CoreML (.mlpackage):
     pip install torch torchvision timm coremltools
     python3 models/scripts/export_coreml.py \
       --mode pytorch \
       --arch mobilenetv3_large_100 \
       --checkpoint path/to/inat_marine_weights.pth \
       --input-size 224 \
       --quantize fp16
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPECIES_JSON = REPO_ROOT / "data" / "marine_species.json"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "models" / "weights"
IOS_RESOURCES_DIR = REPO_ROOT / "ios" / "MarineID" / "Resources"


NEGATIVE_BACKGROUND_ANCHORS = [
    "__neg_diver",
    "__neg_gear",
    "__neg_empty_water",
    "__neg_land_object",
]


def load_class_labels(species_json_path: Path) -> list[str]:
    with open(species_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    species_labels = [
        item["id"]
        for item in data["species"]
        if item.get("rank", "species") == "species"
    ]
    return species_labels + NEGATIVE_BACKGROUND_ANCHORS


def export_starter_model(species_json_path: Path, output_dir: Path, compile_for_ios: bool = True) -> None:
    """Runs the zero-dependency starter CoreML generator and optionally compiles .mlmodelc."""
    from generate_starter_model import generate_mlmodel

    output_dir.mkdir(parents=True, exist_ok=True)
    mlmodel_path = output_dir / "MarineSpeciesClassifier.mlmodel"
    generate_mlmodel(species_json_path, mlmodel_path)

    if compile_for_ios:
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(mlmodel_path), str(output_dir)],
            check=True,
        )
        print(f"[OK] Compiled .mlmodelc at {output_dir / 'MarineSpeciesClassifier.mlmodelc'}")

        if IOS_RESOURCES_DIR.exists():
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(mlmodel_path), str(IOS_RESOURCES_DIR)],
                check=True,
            )
            print(f"[OK] Synced compiled model into iOS bundle: {IOS_RESOURCES_DIR}")


def export_pytorch_to_coreml(
    arch: str,
    checkpoint_path: str | None,
    species_json_path: Path,
    output_dir: Path,
    input_size: int = 224,
    quantize: str = "fp16",
) -> None:
    """Exports a PyTorch / timm marine classifier to CoreML with ClassifierConfig."""
    try:
        import coremltools as ct
        import torch
        import torch.nn as nn
        import timm
    except ImportError as exc:
        print(
            f"[ERROR] Missing required dependency for PyTorch export: {exc}\n"
            "Install via: pip install torch torchvision timm coremltools",
            file=sys.stderr,
        )
        sys.exit(1)

    class_labels = load_class_labels(species_json_path)
    num_classes = len(class_labels)
    print(f"[INFO] Initializing {arch} for {num_classes} marine taxa...")

    base_model = timm.create_model(arch, pretrained=(checkpoint_path is None), num_classes=num_classes)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        base_model.load_state_dict(state, strict=False)
        print(f"[INFO] Loaded checkpoint weights from {checkpoint_path}")

    class NormalizedClassifierWrapper(nn.Module):
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.backbone = backbone
            self.softmax = nn.Softmax(dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.backbone(x)
            return self.softmax(logits)

    model = NormalizedClassifierWrapper(base_model).eval()
    example_input = torch.rand(1, 3, input_size, input_size)
    traced_model = torch.jit.trace(model, example_input)

    image_input = ct.ImageType(
        name="image",
        shape=(1, 3, input_size, input_size),
        scale=1.0 / (255.0 * 0.226),
        bias=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        color_layout=ct.colorlayout.RGB,
    )

    classifier_config = ct.ClassifierConfig(
        class_labels=class_labels,
        predicted_feature_name="classLabel",
        predicted_probabilities_name="classLabelProbs",
    )

    precision = ct.precision.FLOAT16 if quantize == "fp16" else ct.precision.FLOAT32

    mlmodel = ct.convert(
        traced_model,
        inputs=[image_input],
        classifier_config=classifier_config,
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS16,
    )

    mlmodel.author = "Marine ID Project"
    mlmodel.license = "MIT / CC-BY-4.0"
    mlmodel.short_description = (
        f"Marine ID On-Device Classifier ({num_classes} Marine Taxa, {arch})"
    )
    mlmodel.user_defined_metadata["taxonomy_source"] = "iNaturalist Marine Subset"
    mlmodel.user_defined_metadata["backbone_arch"] = arch
    mlmodel.user_defined_metadata["input_resolution"] = f"{input_size}x{input_size}"

    output_dir.mkdir(parents=True, exist_ok=True)
    out_package = output_dir / "MarineSpeciesClassifier.mlpackage"
    mlmodel.save(str(out_package))
    print(f"[OK] Saved CoreML package to: {out_package}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Marine ID CoreML Model Exporter")
    parser.add_argument(
        "--mode",
        choices=["starter", "pytorch"],
        default="starter",
        help="Use 'starter' for zero-dependency bundled model or 'pytorch' for full timm/iNat export.",
    )
    parser.add_argument("--arch", default="mobilenetv3_large_100", help="timm backbone architecture")
    parser.add_argument("--checkpoint", default=None, help="Path to fine-tuned iNaturalist .pth weights")
    parser.add_argument("--input-size", type=int, default=224, help="Input image resolution")
    parser.add_argument("--quantize", choices=["fp16", "fp32"], default="fp16", help="CoreML precision")
    parser.add_argument("--species-json", type=Path, default=DEFAULT_SPECIES_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)

    args = parser.parse_args()
    if args.mode == "starter":
        export_starter_model(args.species_json, args.output_dir)
    else:
        export_pytorch_to_coreml(
            arch=args.arch,
            checkpoint_path=args.checkpoint,
            species_json_path=args.species_json,
            output_dir=args.output_dir,
            input_size=args.input_size,
            quantize=args.quantize,
        )


if __name__ == "__main__":
    main()
