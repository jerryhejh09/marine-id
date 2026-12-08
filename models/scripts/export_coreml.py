#!/usr/bin/env python3
"""
Marine ID — BioCLIP & iNaturalist to CoreML Export Pipeline (`export_coreml.py`)

Exports either:
  1. Starter zero-dependency CoreML fixture (`--mode starter`) for instant unit tests & CI.
  2. Full MIT-licensed BioCLIP ViT-B/16 (`hf-hub:imageomics/bioclip`) fused with a
     precomputed `[N_marine + N_neg, 512]` marine Taxon + Negative Background Anchor
     text-embedding head (`--mode bioclip`) quantized to INT8 (~85 MB) or FP16 (~170 MB).
  3. Custom PyTorch / timm checkpoint (`--mode pytorch`).

Usage:
  python3 models/scripts/export_coreml.py --mode starter
  python3 models/scripts/export_coreml.py --mode bioclip --quantize int8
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

NEGATIVE_ANCHOR_PROMPTS = {
    "__neg_diver": "underwater photograph of a scuba diver wearing a black neoprene wetsuit, dive mask, and fins",
    "__neg_gear": "underwater photograph of diving equipment, regulator, camera housing, or metal boat ladder",
    "__neg_empty_water": "empty open blue underwater ocean column or plain sandy seabed with no marine animal",
    "__neg_land_object": "non-marine terrestrial object, boat deck, human face, or indoor scene",
}

NEGATIVE_ANCHOR_PROMPT_ENSEMBLES: dict[str, list[str]] = {
    "__neg_diver": [
        "a photo of Homo sapiens, scuba diver",
        "a photo of a scuba diver",
        "a photo of a human diver wearing wetsuit and fins",
    ],
    "__neg_gear": [
        "a photo of scuba diving equipment",
        "a photo of an underwater camera housing",
    ],
    "__neg_empty_water": [
        "a photo of empty open blue ocean water",
        "a photo of plain sandy seabed",
    ],
    "__neg_land_object": [
        "a photo of a terrestrial land object",
        "a photo of an indoor room",
    ],
}

SPECIES_PROMPT_ENSEMBLES: dict[str, list[str]] = {
    "pterois_volitans": [
        "a photo of Pterois volitans, Red Lionfish",
        "a photo of Pterois, lionfish",
        "a photo of Pterois miles, Devil Firefish",
    ],
    "dendronephthya_hemprichi": [
        "a photo of Dendronephthya hemprichi, Carnation Soft Coral",
        "a photo of Nephtheidae, broccoli soft coral underwater",
        "a photo of Alcyonacea Nephthea, branching tree soft coral underwater",
        "bushy translucent soft coral polyps blooming on underwater reef",
    ],
    "annella_mollis": [
        "a photo of Annella mollis, Giant Sea Fan",
        "a photo of Subergorgia, gorgonian sea fan",
    ],
    "antennarius_commerson": [
        "a photo of Antennarius commerson, Giant Frogfish",
    ],
    "glossodoris_cincta": [
        "a photo of Glossodoris cincta, Dorid Nudibranch",
        "a photo of Chromodorididae, dorid nudibranch sea slug",
        "a photo of Tambja Nembrotha, nudibranch sea slug",
    ],
    "gymnothorax_javanicus": [
        "a photo of Gymnothorax javanicus, Giant Moray Eel",
        "a photo of Gymnothorax, moray eel",
        "a photo of Muraenidae, moray eel",
    ],
}


def load_species_entries(species_json_path: Path) -> list[dict]:
    with open(species_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        item
        for item in data["species"]
        if item.get("rank", "species") == "species"
    ]


def load_class_labels(species_json_path: Path) -> list[str]:
    species_labels = [item["id"] for item in load_species_entries(species_json_path)]
    return species_labels + NEGATIVE_BACKGROUND_ANCHORS


def build_bioclip_class_prompts(species_json_path: Path) -> tuple[list[str], list[str]]:
    """Builds aligned (class_labels, bioclip_text_prompts) for marine taxa + negative anchors."""
    species_entries = load_species_entries(species_json_path)
    labels: list[str] = []
    prompts: list[str] = []

    for item in species_entries:
        labels.append(item["id"])
        sci_name = item["scientificName"]
        common_name = item["commonName"]
        prompts.append(
            f"a photo of {sci_name}, {common_name}"
        )

    for anchor_id in NEGATIVE_BACKGROUND_ANCHORS:
        labels.append(anchor_id)
        prompts.append(NEGATIVE_ANCHOR_PROMPTS[anchor_id])

    return labels, prompts


def build_bioclip_prompt_ensemble(species_json_path: Path) -> tuple[list[str], list[list[str]]]:
    """Builds aligned (class_labels, list_of_prompt_variants_per_class) for multi-prompt ensembling."""
    species_entries = load_species_entries(species_json_path)
    labels: list[str] = []
    prompt_groups: list[list[str]] = []

    for item in species_entries:
        sid = item["id"]
        labels.append(sid)
        sci_name = item["scientificName"]
        common_name = item["commonName"]
        default_prompt = f"a photo of {sci_name}, {common_name}"
        prompt_groups.append(SPECIES_PROMPT_ENSEMBLES.get(sid, [default_prompt]))

    for anchor_id in NEGATIVE_BACKGROUND_ANCHORS:
        labels.append(anchor_id)
        prompt_groups.append(
            NEGATIVE_ANCHOR_PROMPT_ENSEMBLES.get(anchor_id, [NEGATIVE_ANCHOR_PROMPTS[anchor_id]])
        )

    return labels, prompt_groups


def compile_and_sync_ios_bundle(model_path: Path, output_dir: Path) -> None:
    import shutil

    target_local = output_dir / "MarineSpeciesClassifier.mlmodelc"
    if target_local.exists():
        shutil.rmtree(target_local)
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(model_path), str(output_dir)],
        check=True,
    )
    print(f"[OK] Compiled .mlmodelc at {target_local}")

    if IOS_RESOURCES_DIR.exists():
        target_ios = IOS_RESOURCES_DIR / "MarineSpeciesClassifier.mlmodelc"
        if target_ios.exists():
            shutil.rmtree(target_ios)
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(model_path), str(IOS_RESOURCES_DIR)],
            check=True,
        )
        print(f"[OK] Synced compiled model into iOS bundle: {IOS_RESOURCES_DIR}")


def export_starter_model(
    species_json_path: Path,
    output_dir: Path,
    compile_for_ios: bool = True,
) -> None:
    """Runs the zero-dependency starter CoreML generator and optionally compiles .mlmodelc."""
    from generate_starter_model import generate_mlmodel

    output_dir.mkdir(parents=True, exist_ok=True)
    mlmodel_path = output_dir / "MarineSpeciesClassifier.mlmodel"
    generate_mlmodel(species_json_path, mlmodel_path)

    if compile_for_ios:
        compile_and_sync_ios_bundle(mlmodel_path, output_dir)


def export_bioclip_to_coreml(
    species_json_path: Path,
    output_dir: Path,
    model_id: str = "hf-hub:imageomics/bioclip",
    quantize: str = "int8",
    temperature: float | None = None,
    compile_for_ios: bool = True,
    head_weights_path: Path | None = None,
) -> None:
    """Exports BioCLIP ViT-B/16 fused with a `[N_marine + N_neg, 512]` text-embedding head."""
    try:
        import coremltools as ct
        import open_clip
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        print(
            f"[ERROR] Missing required dependency for BioCLIP export: {exc}\n"
            "Install via: pip install torch open_clip_torch coremltools",
            file=sys.stderr,
        )
        sys.exit(1)

    class_labels, prompt_groups = build_bioclip_prompt_ensemble(species_json_path)
    num_classes = len(class_labels)
    print(f"[INFO] Loading {model_id} and precomputing {num_classes} taxonomic + negative embeddings...")

    clip_model, _, _ = open_clip.create_model_and_transforms(model_id)
    tokenizer = open_clip.get_tokenizer(model_id)
    clip_model.eval()

    with torch.no_grad():
        if head_weights_path is not None and head_weights_path.exists():
            ckpt = torch.load(head_weights_path, map_location="cpu", weights_only=False)
            if ckpt.get("class_labels") != class_labels:
                raise ValueError(
                    f"Head weights class_labels mismatch ({len(ckpt.get('class_labels', []))} vs {len(class_labels)})"
                )
            if "visual_state_dict" in ckpt:
                clip_model.visual.load_state_dict(ckpt["visual_state_dict"], strict=True)
                print(
                    f"[INFO] Loaded fine-tuned BioCLIP visual backbone from {head_weights_path} "
                    f"(WiSE-FT alpha={ckpt.get('wise_alpha', '?')}, val_tta_top1={ckpt.get('val_tta_top1', '?')}%)"
                )
            text_features = F.normalize(ckpt["head_weights"].float(), dim=-1)
            print(
                f"[INFO] Loaded trained cosine head from {head_weights_path} "
                f"(train_photos={ckpt.get('num_train_photos', ckpt.get('num_training_vectors', '?'))})"
            )
        else:
            per_class_embeddings = []
            for group in prompt_groups:
                tokens = tokenizer(group)
                group_feats = F.normalize(clip_model.encode_text(tokens), dim=-1)
                mean_feat = F.normalize(group_feats.mean(dim=0, keepdim=True), dim=-1)
                per_class_embeddings.append(mean_feat)
            text_features = torch.cat(per_class_embeddings, dim=0)  # [N_classes, 512]
        effective_scale = (
            float(temperature)
            if temperature is not None
            else float(clip_model.logit_scale.exp().item())
        )
    print(f"[INFO] Using BioCLIP logit scale: {effective_scale:.2f}")

    class FusedBioCLIPMarineClassifier(nn.Module):
        def __init__(self, visual: nn.Module, head_weights: torch.Tensor, scale: float):
            super().__init__()
            self.visual = visual
            self.register_buffer("head_weights", head_weights.t().contiguous())
            self.register_buffer(
                "mean",
                torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "std",
                torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
            )
            self.scale = scale
            self.softmax = nn.Softmax(dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = (x - self.mean) / self.std
            img_features = self.visual(x)
            img_features = F.normalize(img_features, dim=-1)
            logits = (img_features @ self.head_weights) * self.scale
            return self.softmax(logits)

    fused = FusedBioCLIPMarineClassifier(clip_model.visual, text_features, effective_scale).eval()
    example_input = torch.rand(1, 3, 224, 224)
    traced = torch.jit.trace(fused, example_input)

    # Pixel scaling [0..255] -> [0..1]; exact per-channel OpenCLIP mean/std happens inside forward()
    image_input = ct.ImageType(
        name="image",
        shape=(1, 3, 224, 224),
        scale=1.0 / 255.0,
        bias=[0.0, 0.0, 0.0],
        color_layout=ct.colorlayout.RGB,
    )

    classifier_config = ct.ClassifierConfig(
        class_labels=class_labels,
        predicted_feature_name="classLabel",
    )

    precision = ct.precision.FLOAT32 if quantize == "fp32" else ct.precision.FLOAT16
    mlmodel = ct.convert(
        traced,
        inputs=[image_input],
        classifier_config=classifier_config,
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS16,
    )

    if quantize == "int8":
        op_config = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            weight_threshold=512,
        )
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.linear_quantize_weights(mlmodel, config=config)
    elif quantize in ("palettize4", "palettize6"):
        nbits = 4 if quantize == "palettize4" else 6
        op_config = ct.optimize.coreml.OpPalettizerConfig(
            mode="kmeans",
            nbits=nbits,
            weight_threshold=512,
        )
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config=config)

    is_bioclip2 = "bioclip-2" in model_id.lower()
    arch_label = "BioCLIP-2 ViT-L/14" if is_bioclip2 else "BioCLIP ViT-B/16"
    mlmodel.author = "Marine ID Project"
    mlmodel.license = "MIT / CC-BY-4.0"
    mlmodel.short_description = (
        f"Marine ID {arch_label} Classifier ({num_classes} Marine Taxa + Negative Anchors)"
    )
    mlmodel.user_defined_metadata["taxonomy_source"] = "iNaturalist Marine Subset"
    mlmodel.user_defined_metadata["backbone_arch"] = "bioclip2_vit_l14" if is_bioclip2 else "bioclip_vit_b16"
    mlmodel.user_defined_metadata["input_resolution"] = "224x224"
    mlmodel.user_defined_metadata["quantization"] = quantize

    output_dir.mkdir(parents=True, exist_ok=True)
    out_package = output_dir / "MarineSpeciesClassifier.mlpackage"
    mlmodel.save(str(out_package))
    print(f"[OK] Saved BioCLIP CoreML package to: {out_package}")

    if compile_for_ios:
        compile_and_sync_ios_bundle(out_package, output_dir)


def export_pytorch_to_coreml(
    arch: str,
    checkpoint_path: str | None,
    species_json_path: Path,
    output_dir: Path,
    input_size: int = 224,
    quantize: str = "fp16",
    compile_for_ios: bool = False,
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

    if compile_for_ios:
        compile_and_sync_ios_bundle(out_package, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Marine ID CoreML Model Exporter")
    parser.add_argument(
        "--mode",
        choices=["starter", "bioclip", "pytorch"],
        default="starter",
        help="Use 'starter' for zero-dependency bundled fixture, 'bioclip' for full BioCLIP ViT-B/16, or 'pytorch' for timm export.",
    )
    parser.add_argument("--bioclip-model", default="hf-hub:imageomics/bioclip", help="OpenCLIP BioCLIP model ID")
    parser.add_argument("--head-weights", type=Path, default=None, help="Optional few-shot trained [N, 512] cosine head .pt file")
    parser.add_argument("--arch", default="mobilenetv3_large_100", help="timm backbone architecture")
    parser.add_argument("--checkpoint", default=None, help="Path to fine-tuned iNaturalist .pth weights")
    parser.add_argument("--input-size", type=int, default=224, help="Input image resolution")
    parser.add_argument(
        "--quantize",
        choices=["int8", "palettize6", "palettize4", "fp16", "fp32"],
        default="int8",
        help="CoreML precision / weight compression",
    )
    parser.add_argument("--no-compile", action="store_true", help="Skip xcrun coremlcompiler compile step")
    parser.add_argument("--species-json", type=Path, default=DEFAULT_SPECIES_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)

    args = parser.parse_args()
    compile_for_ios = not args.no_compile

    if args.mode == "starter":
        export_starter_model(args.species_json, args.output_dir, compile_for_ios=compile_for_ios)
    elif args.mode == "bioclip":
        export_bioclip_to_coreml(
            species_json_path=args.species_json,
            output_dir=args.output_dir,
            model_id=args.bioclip_model,
            quantize=args.quantize,
            compile_for_ios=compile_for_ios,
            head_weights_path=args.head_weights,
        )
    else:
        export_pytorch_to_coreml(
            arch=args.arch,
            checkpoint_path=args.checkpoint,
            species_json_path=args.species_json,
            output_dir=args.output_dir,
            input_size=args.input_size,
            quantize=args.quantize,
            compile_for_ios=compile_for_ios,
        )


if __name__ == "__main__":
    main()
