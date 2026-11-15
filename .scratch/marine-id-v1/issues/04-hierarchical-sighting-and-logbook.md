# 04: Hierarchical Sighting Logging, Candidate Override & Rank-Separated Logbook

**What to build:** Upgrade **Sighting** persistence and the **Logbook** so users can log observations at `species`, `genus`, or `family` rank (including directly from a `HigherRankFallback`), select any runner-up candidate from a **Scan**, or search the **Field Guide** to manually override the **Taxon** (recording `IdentificationSource` as `aiMatched`, `candidateSelected`, or `manualOverride`). Each **Sighting** stores both the full photo and the cropped organism thumbnail, and the **Logbook** summary header counts verified `Unique Species` separately from `Higher-Rank Sightings`.

**Blocked by:** 01: XCTest Target & Unified Two-Tier Taxon Field Guide, 02: Three-State Scan Engine with Negative Background Anchors & Hierarchical Fallback

**Status:** ready-for-agent

- [ ] CoreData `Sighting` schema stores `taxonId`, `taxonRank` (`species | genus | family`), `identificationSource` (`aiMatched | candidateSelected | manualOverride`), `fullPhotoFileName`, and `thumbnailFileName`
- [ ] Users can save a **Sighting** directly from a `HigherRankFallback` result at Genus or Family rank
- [ ] Users can switch to a runner-up **Scan** candidate (`candidateSelected`) or search the **Field Guide** (`manualOverride`) before saving a **Sighting**
- [ ] **Logbook** summary metrics report `uniqueSpeciesCount` (distinct species-rank `taxonId`s) separately from `higherRankSightingsCount` (genus/family sightings) and `threatenedSightingsCount`
- [ ] Integration tests against in-memory CoreData verify rank-separated metrics, candidate overrides, and thumbnail persistence
