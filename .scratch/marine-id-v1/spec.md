# Marine ID V1 Specification

Status: ready-for-agent

## Problem Statement

Scuba divers, freedivers, snorkelers, and coastal explorers frequently photograph marine organisms in environments with zero cellular connectivity. Existing identification workflows fail them in four ways:
1. Cloud-dependent vision apps are unusable on dive boats and remote islands.
2. General-purpose 10,000-class nature classifiers are bloated with terrestrial flora and insects, misclassify underwater backgrounds or dive gear as random organisms, and guess wrong species with false confidence when water is murky.
3. Underwater wide-angle cameras (GoPro, action cameras, dome-port housings) capture target organisms that occupy only 5%–15% of the frame or include multiple co-occurring species (such as a clownfish inside a sea anemone), causing standard full-frame center-crop classifiers to lose fine morphological detail.
4. Most divers import photos from dedicated underwater cameras onto their phones after surfacing; apps that overwrite sighting timestamps and coordinates with the phone's current time and location destroy the original dive time and GPS metadata embedded in the photo's EXIF headers, and force tedious one-by-one logging across a dive roll.

## Solution

Marine ID is an offline-first native iOS application that identifies marine organisms on-device and records verified field observations:
1. **On-Device Biological Vision (`Scan`)**: Uses a quantized BioCLIP (`ViT-B/16`) vision backbone fused with a marine-only taxonomic embedding head and **Negative Background Anchors** (ADR-0001, ADR-0002). Every **Scan** resolves deterministically into one of three outcomes:
   - `SpeciesMatch` when top species confidence is $\ge 60\%$.
   - `HigherRankFallback` when no single species reaches $60\%$ but candidate probabilities aggregated to a shared Genus or Family reach $\ge 50\%$.
   - `Unrecognized` when a **Negative Background Anchor** wins or similarity falls below threshold.
2. **Promptable Still-Photo Segmentation (`Subject Mask`)**: Integrates Meta's SAM 2 Tiny (`coreml-sam2-tiny`) for still photos (ADR-0003). By default, saliency detection seeds an initial **Subject Mask**; users can also tap any organism (or drag a box) in a multi-species reef photo to segment that exact target, see a glowing contour overlay, and run a **Scan** on a 15%-padded bounding-box crop of the original image.
3. **Two-Tier Hierarchical `Field Guide` (`Taxon`)**: Models Families, Genera, and Species as unified **Taxon** nodes. Combines **Tier 1 Taxa** (50–100 featured Indo-Pacific and China coastal species with full bilingual descriptions, diagnostic markers, and venom/first-aid warnings) with **Tier 2 Taxa** (500–2,000 broad marine species from iNaturalist taxonomy that automatically inherit ecological overview prose from their parent Family **Taxon**).
4. **EXIF-Aware Single & Batch `Dive Roll Scan` into `Logbook` (`Sighting`)**: Extracts original EXIF capture timestamps and GPS coordinates on photo import, supports multi-photo **Dive Roll Scan** queues sharing a single dive site name, allows logging **Sightings** at Species, Genus, or Family rank with candidate or manual overrides (**Identification Source**), stores both the full photo and the cropped organism thumbnail, and tracks verified species counts separately from higher-rank sightings in the **Logbook**.

## User Stories

1. As a diver on an offshore liveaboard with no internet, I want to run species identification entirely offline on my iPhone, so that I can identify marine life immediately between dives.
2. As an underwater photographer shooting with a wide-angle action camera, I want the app to automatically detect and crop around a small marine organism in my photo before running classification, so that background reef and water do not drown out the subject's features.
3. As a diver looking at a photo containing both a clownfish and a sea anemone, I want to tap directly on either organism in the photo to segment it with a visible contour outline and re-run identification on that specific target, so that I can identify each co-occurring species independently.
4. As a user who prefers manual framing, I want to drag a bounding box around a partially camouflaged organism to trigger segmentation and re-scanning, so that I can guide the model when automatic saliency picks the wrong coral head.
5. As a diver photographing a fish in murky water where species-level features are indistinct, I want the **Scan** to fall back to the shared Genus or Family when aggregated probability is $\ge 50\%$, so that I receive an honest taxonomic group (e.g., "Damselfishes & Clownfish — Family Pomacentridae") instead of a confidently wrong species guess.
6. As a user who accidentally scans a photo of a dive fin, boat deck, or human face, I want the **Scan** to return `Unrecognized` via **Negative Background Anchors**, so that non-marine objects are never misreported as marine species.
7. As a diver encountering a venomous or lethal organism (such as a Greater Blue-ringed Octopus or Red Lionfish), I want to see an immediate high-contrast safety and first-aid alert banner on the **Taxon** detail sheet, so that I know not to touch it and how to respond to envenomation.
8. As a bilingual user, I want every **Taxon** to display English common name, Chinese common name, and italicized Latin binomial name, and to be searchable in any of those languages in the **Field Guide**, so that I can cross-reference species across local dive guides and scientific literature.
9. As a user browsing a **Tier 2 Taxon** in the **Field Guide**, I want the detail sheet to display its exact binomial name, common names, IUCN Red List status, 7-rank taxonomic hierarchy, and the inherited ecological description of its parent Family **Taxon**, so that every species page provides meaningful biological context without empty placeholders.
10. As a user viewing a Family or Genus **Taxon** page, I want to see the Family or Genus overview along with a browsable list of all child **Taxa** in the catalog, so that I can compare visually similar species within that group.
11. As a diver importing a photo from my camera roll taken hours or days ago, I want the app to extract the photo's EXIF `DateTimeOriginal` timestamp and EXIF GPS coordinates as the default **Sighting** metadata, falling back to current time and device GPS only when EXIF tags are absent, so that my **Logbook** reflects when and where the dive actually occurred.
12. As a diver returning from a dive with 10–20 photos, I want to select multiple photos at once to enter a **Dive Roll Scan** queue that segments and scans each photo, displays its top match and EXIF timestamp, lets me enter a single shared Dive Site name, and batch-saves the selected **Sightings** to my **Logbook**, so that I don't have to type the dive site 20 times.
13. As a diver reviewing a **Dive Roll Scan** queue, I want to tap any individual photo in the batch to refine its **Subject Mask** or pick a different candidate **Taxon** before batch-saving, so that batch speed does not sacrifice accuracy.
14. As a diver whose **Scan** returned a `HigherRankFallback` (such as Genus *Sphyrna* or Family *Pomacentridae*), I want to log the **Sighting** directly at that Genus or Family rank, so that I can record the encounter honestly without fabricating a species-level ID.
15. As an experienced diver who recognizes that the correct species is the #2 or #3 candidate in the **Scan** results, I want to select that runner-up candidate before saving the **Sighting** (recording `candidateSelected` as the **Identification Source**), so that my **Logbook** is accurate.
16. As a diver who knows the exact species despite an inconclusive **Scan**, I want to search the **Field Guide** from the scan screen to manually assign the **Taxon** to my **Sighting** (recording `manualOverride` as the **Identification Source**), so that I can always log what I saw.
17. As a diver browsing my **Logbook**, I want each **Sighting** row to display the cropped organism thumbnail alongside the **Taxon** name, rank badge, dive site, depth, date, and **Identification Source**, and to open the full photo and **Taxon** details on tap, so that my logbook is visually clear and informative.
18. As a diver tracking my life list in the **Logbook**, I want the summary header to count verified `Unique Species` separately from `Higher-Rank Sightings` (Genus/Family records) and `Threatened Taxa` (IUCN Vulnerable, Endangered, or Critically Endangered), so that a family-level sighting is never double-counted as a distinct species.
19. As a user filtering the **Field Guide**, I want to filter **Taxa** by marine category, IUCN threatened status, and venomous/hazardous status, so that I can study local marine life before a dive trip.
20. As a developer or contributor updating the marine catalog, I want a single reproducible model & data pipeline script that compiles the **Taxon** catalog database and fuses the BioCLIP ViT-B/16 image encoder with updated marine **Taxon** and **Negative Background Anchor** text embeddings into CoreML, so that adding new species never requires retraining the vision backbone.

## Implementation Decisions

- **Unified `Taxon` Domain Model & Two-Tier Catalog (`CatalogModule`)**:
  - Represent `family`, `genus`, and `species` nodes in a single unified `Taxon` entity keyed by stable `id` (and optional `inatTaxonId`), carrying `rank` (`family | genus | species`), `tier` (`tier1 | tier2`), `parentId`, `commonName`, `chineseName`, `scientificName`, `category`, `iucnStatus`, `hazardLevel`, `hazardWarning`, `depthRangeMeters`, `maxSizeCm`, `description`, `habitat`, `identificationMarkers`, `regions`, `colorPalette`, and `heroSymbol`.
  - When a `tier2` species lacks its own `description` or `habitat`, resolving its profile dynamically inherits the `description` and `habitat` of its ancestor `family` `Taxon`.
  - Provide indexed lookup by `id`, `rank`, `parentId` (to list child genera/species of a family), and fast multi-field search across English name, Chinese name, scientific name, and family.

- **Promptable Still-Photo Segmentation (`SubjectSegmentationModule`, ADR-0003)**:
  - Encapsulate still-photo segmentation behind a deep module interface accepting an image and an optional prompt (`autoSaliency`, `point(NormalizedPoint)`, or `box(NormalizedRect)`), returning a `SubjectMask` containing:
    1. A foreground contour/mask for UI overlay rendering.
    2. A tight normalized bounding box around the segmented organism.
    3. A 15%-padded rectangular crop of the original unmasked image (`croppedImage`) to feed into the classifier and store as the **Sighting** organism thumbnail.
  - Cache the image encoder features per loaded still photo so subsequent `point` or `box` prompts execute only the lightweight prompt/mask decoder pass.
  - When the CoreML SAM 2 Tiny package (`SAM2TinyImageEncoder`, `SAM2TinyPromptEncoder`, `SAM2TinyMaskDecoder`) is present in the bundle, execute it via CoreML; when running in lightweight test/simulator environments without the 78 MB package, fall back transparently to Apple `Vision` saliency/foreground segmentation under the exact same `SubjectSegmentationModule` contract.

- **Three-State BioCLIP `Scan` Engine (`ScanEngineModule`, ADR-0001, ADR-0002)**:
  - Encapsulate visual classification and taxonomic post-processing behind a single `ScanEngine` interface that accepts an input image (either a live camera frame or a `SubjectMask.croppedImage`) and returns a `Scan` value object:
    ```swift
    enum ScanOutcome: Equatable {
        case speciesMatch(topCandidate: TaxonCandidate, alternatives: [TaxonCandidate])
        case higherRankFallback(rankTaxon: Taxon, aggregatedConfidence: Double, memberCandidates: [TaxonCandidate])
        case unrecognized(reason: UnrecognizedReason)
    }
    ```
  - **Negative Background Anchor Gate**: If the highest-scoring class in the raw model output is a **Negative Background Anchor** (prefixed with `__neg_`, e.g., `__neg_diver`, `__neg_gear`, `__neg_empty_water`, `__neg_land_object`) or if the total probability mass on negative anchors exceeds $40\%$ (or top marine probability $< 20\%$), return `.unrecognized`.
  - **Species Match Gate**: Otherwise, normalize probabilities across marine species classes. If the top-1 species confidence is $\ge 0.60$, return `.speciesMatch`.
  - **Higher-Rank Fallback Gate**: If top-1 species confidence is $< 0.60$, aggregate probabilities of the top-10 species by their parent `genus` and parent `family`. If the top genus or family reaches aggregated confidence $\ge 0.50$, return `.higherRankFallback` bound to that Genus or Family `Taxon` along with the contributing species candidates; otherwise return `.unrecognized`.

- **EXIF Metadata Extractor & `Dive Roll Scan` Coordinator (`PhotoImportModule`)**:
  - Extract `DateTimeOriginal` / `DateTimeDigitized` and `{GPS}` (`Latitude`, `LatitudeRef`, `Longitude`, `LongitudeRef`, `Altitude`) from raw photo `Data` via `ImageIO` (`CGImageSourceCopyPropertiesAtIndex`) before creating a `UIImage` (since `UIImage` strips EXIF dictionaries).
  - Support both single-photo selection (routing straight to interactive `Subject Mask` + `Scan` detail view) and multi-photo selection (`Dive Roll Scan` batch queue processing each photo's EXIF + initial `Subject Mask` + `Scan`, allowing per-item inspection/override and one-tap batch logging with a shared Dive Site name).

- **Hierarchical `Sighting` Persistence & `Logbook` Analytics (`LogbookModule`)**:
  - Persist `Sighting` records in CoreData with: `id`, `taxonId`, `taxonRank` (`species | genus | family`), `commonName`, `scientificName`, `confidence`, `identificationSource` (`aiMatched | candidateSelected | manualOverride`), `timestamp`, `hasLocation`, `latitude`, `longitude`, `locationName`, `depthMeters`, `notes`, `fullPhotoFileName`, and `thumbnailFileName` (the SAM-cropped organism thumbnail).
  - Compute `Logbook` summary metrics with strict rank separation:
    - `uniqueSpeciesCount`: count of distinct `taxonId`s where `taxonRank == .species`.
    - `higherRankSightingsCount`: count of sightings where `taxonRank == .genus || taxonRank == .family`.
    - `threatenedSightingsCount`: count of sightings whose resolved `Taxon` has an IUCN status of `VU`, `EN`, or `CR`.

- **Reproducible Model & Catalog Export Pipeline (`ModelPipeline`)**:
  - Provide Python scripts under `models/scripts/` to:
    1. Build the two-tier marine catalog (merging curated Tier 1 species, Family descriptions, and iNaturalist Tier 2 marine taxa).
    2. Export the fused BioCLIP (`imageomics/bioclip`) ViT-B/16 + marine/negative-anchor text embedding head to CoreML (`MarineSpeciesClassifier.mlpackage` / `.mlmodelc`), and download/compile `apple/coreml-sam2-tiny`, while keeping a fast deterministic starter/fixture `.mlmodel` generator for instant zero-download unit tests and CI builds.

## Testing Decisions

- **What Makes a Good Test**:
  - Tests must assert observable behavior and outputs across module boundaries using domain inputs and outputs, never internal private state, CoreData NSManagedObject internals, or UI view hierarchy layout details.
- **Primary Testing Seams**:
  1. **`ScanPipeline` Seam (`ScanEngine` + `SubjectSegmentation` + `EXIFExtractor`)**:
     - Given raw probability distributions (or fixture images), verify the exact transitions between `.speciesMatch` ($\ge 60\%$), `.higherRankFallback` (top species $< 60\%$ but shared Family/Genus sum $\ge 50\%$), and `.unrecognized` (when a `__neg_*` anchor leads or all probabilities are diffuse).
     - Given an image and a point/box prompt, verify `SubjectSegmentationModule` produces a valid normalized bounding box and a 15%-padded crop within image bounds.
     - Given JPEG/HEIC image data with embedded EXIF `DateTimeOriginal` and GPS tags, verify `EXIFExtractor` parses the exact capture `Date` and signed `(latitude, longitude)` coordinates, and returns `nil` cleanly when tags are absent.
  2. **`FieldGuide & Logbook` Seam (`CatalogService` + `PersistenceController` + `DiveRollScan`)**:
     - Verify unified `Taxon` lookup for `family`, `genus`, and `species` ranks, child species listing under a Family, and automatic inheritance of parent Family ecological description by `Tier 2 Taxa`.
     - Verify logging `Sighting` records at both `species` and `family`/`genus` ranks with each `IdentificationSource` (`aiMatched`, `candidateSelected`, `manualOverride`), batch saving a `Dive Roll Scan` with a shared Dive Site name, and verifying that `Logbook` statistics count `uniqueSpeciesCount` separately from `higherRankSightingsCount`.

## Out of Scope

- Cloud user accounts, social feeds, or server-side inference APIs (V1 is 100% offline on-device).
- Running SAM 2 Tiny on live 30/60 FPS camera preview video frames (SAM 2 Tiny runs on still captures and imported photos only).
- Native Android implementation in this spec (tracked separately for Phase 2 once iOS V1 slices are complete).
- Automated dive computer Bluetooth sync (depth and dive site are entered via slider/text or read from EXIF).

## Further Notes

- Large compiled weight bundles (`*.mlpackage`, `*.pth`, `*.safetensors` $> 50\text{ MB}$) must be listed in `.gitignore` and generated via the `models/scripts/` pipeline.
