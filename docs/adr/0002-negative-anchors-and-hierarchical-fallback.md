# 0002. Use Negative Background Anchors and Hierarchical Taxon Aggregation in the On-Device Classifier

We will embed negative background anchor prompts alongside marine species embeddings in the BioCLIP classification head and aggregate top species probabilities by Genus and Family to drive a three-state Scan outcome (`SpeciesMatch`, `HigherRankFallback`, `Unrecognized`).

## Context and Trade-offs

A temperature-scaled Softmax over exclusively marine classes can assign high confidence to out-of-domain photos (e.g., dive gear, boat decks, human faces) whenever one species vector has slightly higher cosine similarity than the rest. Running a separate out-of-domain detector network would double memory and latency on-device.

By adding negative background anchor embeddings directly into the `[N_marine + N_neg, 512]` head matrix:
1. Out-of-domain inputs naturally activate a negative anchor (or fall below minimum cosine similarity) and resolve to `Unrecognized` in a single forward pass.
2. Visually ambiguous underwater photos where no single species reaches $\ge 60\%$ confidence, but multiple members of the same Genus or Family sum to $\ge 50\%$, resolve to `HigherRankFallback` rather than guessing a wrong species.
