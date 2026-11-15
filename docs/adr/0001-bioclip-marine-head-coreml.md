# 0001. Use BioCLIP ViT-B/16 with a Fused Marine Taxon Classification Head for On-Device CoreML

We will power on-device marine identification using the MIT-licensed BioCLIP (`imageomics/bioclip`) ViT-B/16 image encoder fused with a precomputed `[N_taxa, 512]` taxonomic text-embedding projection head exported to quantized CoreML (~85 MB INT8 / ~170 MB FP16), rather than a fixed 10,000-class `timm` iNat21 classifier or a custom-trained CNN.

## Considered Options

- **BioCLIP ViT-B/16 + Fused Marine Embedding Head**: Trained on 10M+ biological specimens (TreeOfLife-10M / iNat21). By precomputing text/taxon embeddings only for marine taxa (plus negative background anchors) and baking that matrix as the final InnerProduct layer, the exported CoreML model never predicts terrestrial flora/fauna and allows expanding the marine catalog without retraining the vision backbone.
- **Full `timm` iNat21 Classifier (`convnext_large` / `eva02_large`)**: ~600 MB+ in FP16, and >90% of its 10,000 output classes are terrestrial plants, insects, and birds.
- **Custom MobileNetV3**: Lightweight (~15–25 MB), but requires curating and training on a multi-gigabyte labeled marine image dataset from scratch.

## Consequences

- Adding or removing marine species in the catalog only requires re-running the head-projection export script (seconds on CPU/MPS), not retraining the vision backbone.
- Because ViT-B/16 is ~85 MB in INT8, compiled `.mlmodel` / `.mlpackage` artifacts must be excluded from Git and generated reproducibly by the local model pipeline script.
