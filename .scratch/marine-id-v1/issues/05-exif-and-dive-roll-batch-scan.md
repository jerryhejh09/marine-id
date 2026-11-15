# 05: EXIF Metadata Extraction & Batch Dive Roll Scan Queue

**What to build:** Extract original EXIF capture timestamps (`DateTimeOriginal`) and EXIF GPS coordinates from imported photos as the default **Sighting** time and location, and support selecting multiple photos at once in `PhotosPicker` to enter the **Dive Roll Scan** batch queue. In **Dive Roll Scan**, each photo is automatically segmented and scanned, paired with its EXIF metadata, adjustable individually on tap, and batch-saved to the **Logbook** under a single shared Dive Site name.

**Blocked by:** 03: Promptable Still-Photo Subject Mask Segmentation & 15%-Padded Cropping, 04: Hierarchical Sighting Logging, Candidate Override & Rank-Separated Logbook

**Status:** ready-for-agent

- [ ] `EXIFExtractor` reads `DateTimeOriginal` and signed GPS coordinates (`Latitude`, `LatitudeRef`, `Longitude`, `LongitudeRef`) from raw image `Data` via `ImageIO`, falling back to current date/location only when EXIF tags are absent
- [ ] Selecting a single photo in `PhotosPicker` opens the interactive **Subject Mask** + **Scan** sheet pre-populated with extracted EXIF date and GPS coordinates
- [ ] Selecting multiple photos in `PhotosPicker` opens the **Dive Roll Scan** queue, displaying each photo's cropped thumbnail, EXIF timestamp, and top **Scan** outcome
- [ ] Users can tap any item in the **Dive Roll Scan** queue to refine its **Subject Mask** or override its **Taxon**, enter one shared Dive Site name, and save all checked items to the **Logbook** in one action
- [ ] Automated tests verify EXIF date/GPS extraction on fixture JPEG data and batch **Sighting** creation with shared dive site metadata
