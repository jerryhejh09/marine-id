# 06: BioCLIP + SAM 2 Tiny Full Weights Export Pipeline & End-to-End Verification

**What to build:** Complete the reproducible Python model and catalog pipeline (`models/scripts/`) that builds the expanded two-tier marine **Taxon** catalog, exports the MIT-licensed `imageomics/bioclip` (`ViT-B/16`) vision encoder fused with marine **Taxon** and **Negative Background Anchor** text embeddings into quantized CoreML (`MarineSpeciesClassifier.mlpackage` / `.mlmodelc`), integrates `apple/coreml-sam2-tiny` compilation, configures `.gitignore` to exclude large binary weights, and verifies end-to-end inference on real underwater specimen images.

**Blocked by:** 02: Three-State Scan Engine with Negative Background Anchors & Hierarchical Fallback, 03: Promptable Still-Photo Subject Mask Segmentation & 15%-Padded Cropping

**Status:** ready-for-agent

- [ ] `models/scripts/export_coreml.py` supports exporting `imageomics/bioclip` (`ViT-B/16`) fused with `[N_marine + N_neg, 512]` text embeddings into quantized CoreML while maintaining `--mode starter` for fast zero-download CI/unit test fixtures
- [ ] `models/scripts/` includes a helper to fetch and compile `apple/coreml-sam2-tiny` into the iOS bundle resources
- [ ] `.gitignore` excludes compiled `.mlpackage`, `.mlmodelc`, `.pth`, and `.safetensors` files over 50 MB
- [ ] End-to-end verification confirms `xcodebuild test` passes across all seams
