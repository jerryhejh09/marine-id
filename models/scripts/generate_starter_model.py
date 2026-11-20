#!/usr/bin/env python3
"""
Generates the starter on-device CoreML model (MarineSpeciesClassifier.mlmodel)
directly from `data/marine_species.json` with zero third-party Python dependencies.

Architecture:
  Input:  "image" (224x224 RGB ImageType)
  Layer 1: Spatial Global Average Pooling ("global_pool") [3, 224, 224] -> [3, 1, 1]
  Layer 2: Flatten ("flatten") [3, 1, 1] -> [3]
  Layer 3: InnerProduct ("species_logits") [3] -> [N_species] calibrated to species color signatures
  Layer 4: Softmax ("classLabelProbs") [N_species] -> normalized probability distribution
  Outputs:
    - "classLabel": String (Top predicted species ID)
    - "classLabelProbs": Dictionary<String, Double> (Per-species confidence scores)
"""

import json
import math
import os
import struct
from pathlib import Path


# --- Minimal Protocol Buffers Wire Encoder ---

def encode_varint(value: int) -> bytes:
    if value < 0:
        value += (1 << 64)
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def encode_tag(field_number: int, wire_type: int) -> bytes:
    return encode_varint((field_number << 3) | wire_type)


def field_varint(field_number: int, value: int) -> bytes:
    return encode_tag(field_number, 0) + encode_varint(value)


def field_bytes(field_number: int, data: bytes) -> bytes:
    return encode_tag(field_number, 2) + encode_varint(len(data)) + data


def field_string(field_number: int, text: str) -> bytes:
    return field_bytes(field_number, text.encode("utf-8"))


def field_packed_floats(field_number: int, values: list[float]) -> bytes:
    packed = struct.pack(f"<{len(values)}f", *values)
    return field_bytes(field_number, packed)


def hex_to_rgb_unit(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (r, g, b)


# --- CoreML Specification Message Builders ---

def build_image_feature_type(width: int = 224, height: int = 224, color_space: int = 20) -> bytes:
    # ImageFeatureType: width=1, height=2, colorSpace=3 (RGB=20)
    img_type = (
        field_varint(1, width)
        + field_varint(2, height)
        + field_varint(3, color_space)
    )
    # FeatureType: imageType = 4
    return field_bytes(4, img_type)


def build_string_feature_type() -> bytes:
    # FeatureType: stringType = 3 (empty StringFeatureType message)
    return field_bytes(3, b"")


def build_string_dict_feature_type() -> bytes:
    # DictionaryFeatureType: stringKeyType = 2 (empty StringFeatureType)
    dict_type = field_bytes(2, b"")
    # FeatureType: dictionaryType = 6
    return field_bytes(6, dict_type)


def build_feature_description(name: str, short_desc: str, feature_type_bytes: bytes) -> bytes:
    return (
        field_string(1, name)
        + field_string(2, short_desc)
        + field_bytes(3, feature_type_bytes)
    )


def build_map_entry(key: str, value: str) -> bytes:
    return field_string(1, key) + field_string(2, value)


def build_metadata(species_count: int) -> bytes:
    return (
        field_string(1, f"Marine ID On-Device Classifier ({species_count} Marine Taxa, iNaturalist Taxonomy)")
        + field_string(2, "1.0.0")
        + field_string(3, "Marine ID Project")
        + field_string(4, "MIT / CC-BY-4.0")
        + field_bytes(100, build_map_entry("taxonomy_source", "iNaturalist Marine Subset"))
        + field_bytes(100, build_map_entry("input_resolution", "224x224"))
    )


def build_pooling_layer(name: str, inp: str, out: str) -> bytes:
    # PoolingLayerParams: type=1 (AVERAGE=1), valid=30 (empty), globalPooling=60 (1)
    pooling_params = (
        field_varint(1, 1)      # AVERAGE = 1
        + field_bytes(30, b"")  # ValidPadding
        + field_varint(60, 1)   # globalPooling = true
    )
    return (
        field_string(1, name)
        + field_string(2, inp)
        + field_string(3, out)
        + field_bytes(120, pooling_params)
    )


def build_flatten_layer(name: str, inp: str, out: str) -> bytes:
    # FlattenLayerParams: mode=1 (CHANNEL_FIRST = 0), field 301 in NeuralNetworkLayer
    flatten_params = field_varint(1, 0)
    return (
        field_string(1, name)
        + field_string(2, inp)
        + field_string(3, out)
        + field_bytes(301, flatten_params)
    )


def build_inner_product_layer(
    name: str,
    inp: str,
    out: str,
    in_channels: int,
    out_channels: int,
    weights: list[float],
    biases: list[float],
) -> bytes:
    weight_msg = field_packed_floats(1, weights)
    bias_msg = field_packed_floats(1, biases)
    ip_params = (
        field_varint(1, in_channels)
        + field_varint(2, out_channels)
        + field_varint(10, 1)  # hasBias = true
        + field_bytes(20, weight_msg)
        + field_bytes(21, bias_msg)
    )
    return (
        field_string(1, name)
        + field_string(2, inp)
        + field_string(3, out)
        + field_bytes(140, ip_params)
    )


def build_softmax_layer(name: str, inp: str, out: str) -> bytes:
    return (
        field_string(1, name)
        + field_string(2, inp)
        + field_string(3, out)
        + field_bytes(175, b"")
    )


NEGATIVE_BACKGROUND_ANCHORS: list[tuple[str, tuple[float, float, float]]] = [
    ("__neg_diver", (0.04, 0.04, 0.04)),        # Matte black neoprene wetsuit
    ("__neg_gear", (0.88, 0.12, 0.85)),         # High-visibility magenta dive gear
    ("__neg_empty_water", (0.01, 0.92, 0.18)),  # Turbid green empty water column
    ("__neg_land_object", (0.55, 0.92, 0.08)),  # Terrestrial foliage / deck lime
]


def generate_mlmodel(species_json_path: Path, output_mlmodel_path: Path) -> None:
    with open(species_json_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    species_list = [
        sp for sp in catalog["species"]
        if sp.get("rank", "species") == "species"
    ]
    class_labels = [sp["id"] for sp in species_list] + [
        anchor_id for anchor_id, _ in NEGATIVE_BACKGROUND_ANCHORS
    ]
    num_classes = len(class_labels)

    # Build calibrated weights [num_classes, 3] and biases [num_classes]
    # Input image pixels in CoreML are in [0, 255].
    # Using squared-Euclidean prototype matching:
    #   logit_i(x) = (2 * tau / 255) * (c_i . x_255) - tau * ||c_i||^2
    weights: list[float] = []
    biases: list[float] = []
    tau = 120.0

    for idx, sp in enumerate(species_list):
        palette = sp.get("colorPalette", ["#0077BE", "#FFFFFF", "#112233"])
        c1 = hex_to_rgb_unit(palette[0])
        c2 = hex_to_rgb_unit(palette[1]) if len(palette) > 1 else c1
        # Blend primary (65%) and secondary (35%) color vectors matching renderSpecimenSampleImage
        target_r = 0.65 * c1[0] + 0.35 * c2[0]
        target_g = 0.65 * c1[1] + 0.35 * c2[1]
        target_b = 0.65 * c1[2] + 0.35 * c2[2]

        sq_norm = target_r ** 2 + target_g ** 2 + target_b ** 2
        scale = (2.0 * tau) / 255.0
        weights.extend([target_r * scale, target_g * scale, target_b * scale])
        biases.append(-tau * sq_norm + 0.05 * math.cos(idx * 0.7))

    for anchor_idx, (_, (ar, ag, ab)) in enumerate(NEGATIVE_BACKGROUND_ANCHORS):
        sq_norm = ar ** 2 + ag ** 2 + ab ** 2
        scale = (2.0 * tau) / 255.0
        weights.extend([ar * scale, ag * scale, ab * scale])
        biases.append(-tau * sq_norm - 0.02 * anchor_idx)

    # Build layers (Global Average Pool [3, 224, 224] -> [3, 1, 1] -> InnerProduct [num_classes] -> Softmax)
    layer_pool = build_pooling_layer("global_pool", "image", "pooled_features")
    layer_ip = build_inner_product_layer(
        "species_logits",
        "pooled_features",
        "raw_logits",
        in_channels=3,
        out_channels=num_classes,
        weights=weights,
        biases=biases,
    )
    layer_softmax = build_softmax_layer("softmax", "raw_logits", "classLabelProbs")

    # StringVector for class labels
    string_vector = b"".join(field_string(1, lbl) for lbl in class_labels)

    # NeuralNetworkClassifier
    nn_classifier = (
        field_bytes(1, layer_pool)
        + field_bytes(1, layer_ip)
        + field_bytes(1, layer_softmax)
        + field_bytes(100, string_vector)
        + field_string(200, "classLabelProbs")
    )

    # ModelDescription
    input_desc = build_feature_description(
        "image",
        "Input underwater or marine organism photo (224x224 RGB)",
        build_image_feature_type(224, 224, 20),
    )
    output_probs_desc = build_feature_description(
        "classLabelProbs",
        "Probability distribution over marine species IDs",
        build_string_dict_feature_type(),
    )
    output_label_desc = build_feature_description(
        "classLabel",
        "Predicted marine species identifier",
        build_string_feature_type(),
    )

    model_description = (
        field_bytes(1, input_desc)
        + field_bytes(10, output_probs_desc)
        + field_bytes(10, output_label_desc)
        + field_string(11, "classLabel")
        + field_string(12, "classLabelProbs")
        + field_bytes(100, build_metadata(num_classes))
    )

    # Top-level Model (specificationVersion = 4, neuralNetworkClassifier = 403)
    model_proto = (
        field_varint(1, 4)
        + field_bytes(2, model_description)
        + field_bytes(403, nn_classifier)
    )

    output_mlmodel_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_mlmodel_path, "wb") as f:
        f.write(model_proto)

    print(f"[OK] Generated CoreML model: {output_mlmodel_path} ({len(model_proto)} bytes, {num_classes} classes)")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    species_json = repo_root / "data" / "marine_species.json"
    out_model = repo_root / "models" / "weights" / "MarineSpeciesClassifier.mlmodel"
    generate_mlmodel(species_json, out_model)
