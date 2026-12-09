# Backlog: Dedicated Cloud Marine VLM (Qwen2.5-VL-7B LoRA)

- **Status**: `needs-triage` / Backlog (deferred per user request on 2026-12-09)
- **Goal**: Train a dedicated cloud-hosted marine Vision-Language Model (`Qwen2.5-VL-7B-Instruct` + LoRA) on the 1,000-species / 54,541-photo research-grade underwater dataset (`root@23.238.122.140:/root/marine-id-fetch/marine_train_1000.tar.gz`) to serve as an optional high-resolution cloud verification tier ("Visual-RAG + BioCLIP-2 Top-5 final judge") alongside the offline 1,000-species BioCLIP-2 model.

## Planned Scope (when prioritized)
1. Convert the 1,000-species dataset + `data/marine_species.json` metadata into Qwen2.5-VL JSONL instruction format (including ~10% close-up crops, ~5% diver/gear/empty-water negative refusals, and geographic region context).
2. Fine-tune `Qwen2.5-VL-7B-Instruct` LoRA (`r=16~32`, vision projector + LLM attention) on a single rented A100 80G (~8–10 hours, est. ¥80–150).
3. Quantize merged weights to 4-bit AWQ (~5.5–6 GB) and deploy behind a Serverless GPU HTTP endpoint (Modal / RunPod Serverless, ~¥0.003/request, ¥0 idle) invoked by iOS `ScanEngine` when online and user taps "Cloud High-Precision Verify".
