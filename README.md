# Marine ID

**Offline-first iOS Marine Species Identification App** — 面向潜水员与水下摄影师的 **100% 离线** 端侧海洋生物识别与潜水日志应用。

Built with **SwiftUI + CoreML + Vision + CoreData**, powered by on-device **SAM 2 Tiny** interactive segmentation and fine-tuned **BioCLIP** taxonomic vision models covering **200 dive-relevant marine species** — no internet connection required on dive boats or remote islands.

---

## Key Features / 核心特性

- **100% Offline On-Device AI / 完全离线端侧推理**
  - Runs entirely on iPhone (Apple Neural Engine / GPU / CPU) with zero cloud dependency.
  - Compact **~83 MB** INT8-quantized CoreML classifier (`MarineSpeciesClassifier.mlmodelc`) bundled directly in the app.
- **Interactive Subject Segmentation (SAM 2 Tiny CoreML) / 交互式主体抠图**
  - Automatic saliency detection on import, plus **tap-to-segment (Point Prompt)** and **drag-to-segment (Box Prompt)** with cached image embeddings.
  - Aspect-ratio-preserving near-square cropping (`<= 1.25:1`) prevents elongated species (e.g. Thresher Sharks, Ribbon Eels, Manta Rays) from losing their tail or silhouette.
- **200 Marine Species Offline Field Guide / 200 种潜水常见海洋生物离线图鉴**
  - Covers Indo-Pacific, Coral Triangle, Red Sea, Caribbean, and global dive favorites across 6 categories:
    - **Bony Fishes (76)**: Clownfish, Butterflyfish, Angelfish, Frogfish, Pygmy Seahorse, Moray & Ribbon Eels, Lionfish, Mandarin Fish, etc.
    - **Invertebrates (55)**: 17+ Nudibranch species (incl. *Goniobranchus coi*, Sea Bunny, Leaf Sheep), Mimic & Blue-ringed Octopus, Cuttlefish, Harlequin Shrimp, Christmas Tree Worm, etc.
    - **Corals, Anemones & Jellies (27)**: Staghorn, Table, Brain, Blue Coral, Soft Corals, Giant Sea Fan, Bubble-tip & Magnificent Anemones, etc.
    - **Sharks & Rays (23)**: Whale Shark, Pelagic Thresher Shark, Manta Rays, Hammerheads, Reef Sharks, Bluespotted Ribbontail Ray, etc.
    - **Marine Reptiles (10)**: Green, Hawksbill, Loggerhead, Olive Ridley & Leatherback Sea Turtles, Sea Kraits, Marine Iguana.
    - **Marine Mammals (9)**: Humpback Whale, Orca, Sperm Whale, Blue Whale, Bottlenose & Spinner Dolphins, Dugong.
  - Bilingual English & Chinese names, full taxonomic hierarchy (Kingdom → Species), IUCN conservation status, depth range, identification markers, and **Venomous / Deadly hazard warnings**.
- **Underwater Dual-View TTA & Three-State Taxonomic Safety / 水下双视角融合与三态防误报**
  - **Dual-View Underwater TTA**: Fuses predictions from the original crop (60%) and a lightweight Gray-World red-channel restored view (40%) to counter underwater blue color cast.
  - **Three-State Decision Engine**:
    1. **Species Match** (`>= 60%`): Direct species identification.
    2. **Higher-Rank Fallback** (`>= 50%` genus/family mass): Safely backs off to Genus or Family with Top-3 candidates when visually similar sister species compete.
    3. **Unrecognized / Negative Anchor Rejection**: Dedicated negative anchors (`__neg_diver`, `__neg_gear`, `__neg_empty_water`, `__neg_land_object`) block scuba divers, photographers, and empty water from polluting the dive log.
- **Dive Roll Batch Scan & Sightings Logbook / 潜摄批量识别与日志**
  - Import multiple dive photos at once with EXIF timestamp/GPS extraction, manual field-guide override, and persistent CoreData sightings logbook.

---

## On-Device Pipeline / 端侧识别架构

```mermaid
flowchart LR
    A["Dive Photo / Camera Frame"] --> B["SAM 2 Tiny CoreML<br/>(Auto / Tap / Box Prompt)"]
    B --> C["Near-Square Context Crop<br/>(<= 1.25:1, preserves tail/fins)"]
    C --> D1["View 1: Original Crop (60%)"]
    C --> D2["View 2: Underwater Red-Channel<br/>White Balance (40%)"]
    D1 --> E["BioCLIP CoreML Classifier<br/>(200 Species + 4 Negative Anchors)"]
    D2 --> E
    E --> F{"Three-State ScanEngine"}
    F -->|">= 60% Species"| G["Species Match + Hazard Alert"]
    F -->|"Ambiguous Sister Taxa"| H["Genus / Family Fallback + Top-3"]
    F -->|"Diver / Water / Low Conf"| I["Unrecognized (Logging Blocked)"]
```

---

## Benchmark Progression (200 Species, Held-Out Unseen Underwater Photos)

Evaluated on **2,164 strictly held-out unseen iNaturalist research-grade underwater photos** across all 200 marine species (zero training/test overlap):

| Stage | Model & Training Method | On-Device Size | 200-Species Top-1 | 200-Species Top-3 |
| --- | --- | :---: | :---: | :---: |
| Baseline | BioCLIP-1 ViT-B/16 (Zero-Shot Text Prompts) | 83 MB (INT8) | 53.84% | 69.82% |
| Few-Shot Head | Frozen Backbone + Cosine Linear Probe (30 imgs/class) | 83 MB (INT8) | 80.30% | 90.80% |
| End-to-End Fine-Tune | Unfrozen Top 4 ViT-B/16 Blocks + 80 imgs/class + WiSE-FT + TTA | 83 MB (INT8) | 85.07% | 94.73% |
| **Knowledge Distillation** | **BioCLIP-2 (ViT-L/14, 89.2% Teacher) → Distilled ViT-B/16 Student + TTA** | **83 MB (INT8)** | **85.86%** | **95.38%** |

---

## Repository Structure / 目录结构

```text
marine-id/
├── ios/                              # Native iOS app (SwiftUI, CoreML, Vision, CoreData, iOS 16+)
│   ├── MarineID.xcodeproj
│   └── MarineID/
│       ├── App/                      # App entry point
│       ├── Models/                   # Taxon, Taxonomy, IUCNStatus, HazardLevel
│       ├── Services/                 # ScanEngine, SubjectSegmentationService, SpeciesCatalogService, Persistence
│       ├── Features/                 # CameraIdentifyView, SubjectMaskPhotoView, DiveRollScan, Encyclopedia, Logbook
│       └── Resources/                # Bundled marine_species.json + compiled .mlmodelc models
├── data/
│   └── marine_species.json           # 200-species bilingual taxonomy catalog with verified iNaturalist taxon IDs
├── models/
│   ├── scripts/
│   │   ├── build_catalog_200.py      # Generates & validates the 200-species catalog
│   │   ├── vps_fetch_dataset.py      # Zero-dependency VPS photo fetcher (Python 3 + curl) with held-out exclusions
│   │   ├── train_fewshot_head.py     # Fast frozen-backbone WiSE-FT cosine head trainer
│   │   ├── train_bioclip_finetune.py # Apple Silicon MPS end-to-end ViT fine-tuning + WiSE-FT + TTA eval
│   │   ├── distill_bioclip2_to_vitb16.py # BioCLIP-2 (ViT-L/14) -> ViT-B/16 knowledge distillation pipeline
│   │   ├── export_coreml.py          # CoreML converter (INT8 / 4-bit & 6-bit palettization / FP16) + iOS bundle sync
│   │   ├── fetch_sam2_tiny.py        # SAM 2 Tiny CoreML converter & MIL shape patcher
│   │   ├── sim_eval_harness.swift    # End-to-end iOS Simulator evaluation harness
│   │   └── test_pipeline.py          # Python ML pipeline unit tests
│   └── weights/                      # Compiled CoreML packages & model checkpoints
├── docs/                             # Architecture Decision Records (ADRs) and domain docs
├── android/                          # Reserved for Phase 2 (Kotlin + Jetpack Compose + LiteRT)
└── GLOSSARY.md                       # Domain terminology
```

---

## Quick Start (iOS) / 快速运行

### 1. Open in Xcode
```bash
open ios/MarineID.xcodeproj
```

### 2. Build for iOS Simulator via CLI
```bash
xcodebuild -project ios/MarineID.xcodeproj \
  -scheme MarineID \
  -sdk iphonesimulator \
  -configuration Debug \
  -derivedDataPath /tmp/MarineIDBuild \
  ARCHS=arm64 \
  CODE_SIGNING_ALLOWED=NO \
  build
```

### 3. Install on a Booted Simulator
```bash
xcrun simctl install booted /tmp/MarineIDBuild/Build/Products/Debug-iphonesimulator/MarineID.app
```

---

## Model Training & CoreML Export Pipeline / 模型训练与导出

### 1. Fetch 200-Species Underwater Training Dataset (Standalone VPS or Local)
Only requires Python 3 + `curl` (no PyTorch needed on the fetch server):
```bash
python3 models/scripts/vps_fetch_dataset.py \
  --species-json data/marine_species.json \
  --out-dir ./marine_train_200 \
  --archive ./marine_train_200.tar.gz \
  --per-species 80 \
  --diver-negatives 60
```

### 2. Fine-Tune or Distill on Apple Silicon Mac (MPS GPU)
```bash
# Option A: End-to-end fine-tune BioCLIP ViT-B/16 (top 4 blocks)
HF_HUB_OFFLINE=1 python3 models/scripts/train_bioclip_finetune.py \
  --train-dir /tmp/MarineIDTrainData200 \
  --epochs 12 --batch-size 64 --unfreeze-blocks 4

# Option B: Distill BioCLIP-2 (ViT-L/14) Teacher into 83 MB ViT-B/16 Student
HF_HUB_OFFLINE=1 python3 models/scripts/distill_bioclip2_to_vitb16.py \
  --train-dir /tmp/MarineIDTrainData200 \
  --epochs 10 --batch-size 64 --unfreeze-blocks 6
```

### 3. Export & Sync CoreML Model into iOS Bundle
```bash
# Export 83 MB INT8 BioCLIP-1 ViT-B/16 model
HF_HUB_OFFLINE=1 python3 models/scripts/export_coreml.py \
  --mode bioclip \
  --quantize int8 \
  --head-weights models/weights/bioclip_distilled_vitb16.pt

# Or export 4-bit palettized BioCLIP-2 ViT-L/14 (~150 MB)
HF_HUB_OFFLINE=1 python3 models/scripts/export_coreml.py \
  --mode bioclip \
  --bioclip-model hf-hub:imageomics/bioclip-2 \
  --quantize palettize4 \
  --head-weights models/weights/bioclip2_finetuned_vitl14.pt
```

### 4. Run Python Pipeline Tests
```bash
python3 models/scripts/test_pipeline.py
```

---

## License

MIT / CC-BY-4.0 (species taxonomy and photographic training metadata sourced from iNaturalist Research-Grade observations).
