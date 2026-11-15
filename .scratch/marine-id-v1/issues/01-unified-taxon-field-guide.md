# 01: XCTest Target & Unified Two-Tier Taxon Field Guide

**What to build:** Establish the automated test target for the iOS application and upgrade the marine catalog into a unified hierarchical `Taxon` model (`family`, `genus`, `species`) supporting both `Tier 1 Taxon` (featured species with full bilingual descriptions, diagnostic markers, and safety alerts) and `Tier 2 Taxon` (broad marine species that automatically inherit ecological descriptions from their parent Family `Taxon`). Users can browse and search the **Field Guide** in English, Chinese, or Latin scientific name, view a Family or Genus page with all its child Taxa listed, and open any Tier 2 species page with complete inherited family context.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] An automated test target runs via `xcodebuild test` and verifies behavior through the catalog module's public interface
- [ ] Every `Taxon` node has an explicit `rank` (`family`, `genus`, or `species`), `tier` (`tier1` or `tier2`), and `parentId` linking species to genera and genera to families
- [ ] Resolving a `Tier 2 Taxon` that has no custom description or habitat returns the inherited description and habitat of its ancestor Family `Taxon`
- [ ] Querying child Taxa for a Family or Genus returns all member species/genera in the catalog, and the **Field Guide** detail view displays those member Taxa for navigation
- [ ] Searching and filtering the **Field Guide** by English name, Chinese name, scientific name, category, IUCN threatened status, and hazard status passes unit tests
