# 02: Three-State Scan Engine with Negative Background Anchors & Hierarchical Fallback

**What to build:** Upgrade the on-device **Scan** pipeline and UI so every frame or photo produces one of three honest outcomes: `SpeciesMatch` when top species confidence is $\ge 60\%$, `HigherRankFallback` when top species confidence is $< 60\%$ but candidate probabilities aggregated to a shared Genus or Family reach $\ge 50\%$, or `Unrecognized` when a **Negative Background Anchor** (`__neg_*`) leads or all marine probabilities are below threshold. The scan overlay and detail view render species matches, genus/family fallback cards with contributing species candidates, and clear guidance when no marine organism is recognized.

**Blocked by:** 01: XCTest Target & Unified Two-Tier Taxon Field Guide

**Status:** ready-for-agent

- [ ] CoreML model generator and classification head include **Negative Background Anchors** (`__neg_diver`, `__neg_gear`, `__neg_empty_water`, `__neg_land_object`) alongside marine species labels
- [ ] `ScanEngine` returns `.unrecognized` when a negative anchor leads or total negative anchor probability exceeds threshold
- [ ] `ScanEngine` returns `.speciesMatch` when normalized top-1 marine species confidence is $\ge 60\%$
- [ ] `ScanEngine` returns `.higherRankFallback` bound to the shared Genus or Family `Taxon` when top-1 species is $< 60\%$ and aggregated Genus or Family probability is $\ge 50\%$
- [ ] Camera and photo scan UI displays distinct states for `SpeciesMatch`, `HigherRankFallback`, and `Unrecognized` (blocking one-tap verified species logging on `.unrecognized`)
- [ ] Unit tests verify all three **Scan** state transitions across boundary probability distributions
