# Marine ID (`marine-id`)

Offline-first native mobile application for marine species identification (fish, sharks, rays, sea turtles, marine mammals, corals, and invertebrates) powered by on-device computer vision.

## Repository Structure

- [`ios/`](file:///Users/kevinhe/Development/Antigravity:marine-id/ios): Native iOS app built with SwiftUI, AVFoundation, CoreML + Vision, CoreData, and CoreLocation (iOS 16.0+).
- [`android/`](file:///Users/kevinhe/Development/Antigravity:marine-id/android): Native Android directory reserved for Phase 2 (Kotlin + Jetpack Compose + LiteRT/TFLite).
- [`models/`](file:///Users/kevinhe/Development/Antigravity:marine-id/models): CoreML model generators, compiled weights (`MarineSpeciesClassifier.mlmodelc`), and PyTorch/iNaturalist export pipeline.
- [`data/marine_species.json`](file:///Users/kevinhe/Development/Antigravity:marine-id/data/marine_species.json): Shared offline marine taxonomy database (English & Chinese names, binomial nomenclature, IUCN status, depth ranges, diagnostic markers, and safety alerts).

## Quick Start (iOS)

### 1. Open in Xcode
```bash
open ios/MarineID.xcodeproj
```

### 2. Command-Line Build (Simulator)
```bash
xcodebuild -project ios/MarineID.xcodeproj \
  -scheme MarineID \
  -sdk iphonesimulator \
  -configuration Debug \
  ARCHS=arm64 \
  CODE_SIGNING_ALLOWED=NO \
  build
```

### 3. Refresh or Export CoreML Weights
```bash
# Regenerate and compile the zero-dependency starter CoreML model:
python3 models/scripts/export_coreml.py --mode starter

# Convert a full PyTorch / timm iNaturalist checkpoint to CoreML:
python3 models/scripts/export_coreml.py \
  --mode pytorch \
  --arch mobilenetv3_large_100 \
  --checkpoint path/to/inat_marine_weights.pth \
  --quantize fp16
```
