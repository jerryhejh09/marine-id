# 03: Promptable Still-Photo Subject Mask Segmentation & 15%-Padded Cropping

**What to build:** Add still-photo **Subject Mask** segmentation so wide-angle underwater photos and multi-species scenes are accurately cropped around the target organism before running a **Scan**. When a photo is captured or imported, automatic saliency seeds the initial **Subject Mask**; tapping any organism (Point Prompt) or dragging a rectangle (Box Prompt) on the photo segments that specific target using Meta SAM 2 Tiny (with native Vision saliency fallback), renders a glowing contour overlay on the photo, and crops the unmasked original image to the mask's bounding box (+15% context margin) for **Scan** classification.

**Blocked by:** 02: Three-State Scan Engine with Negative Background Anchors & Hierarchical Fallback

**Status:** ready-for-agent

- [ ] Still-photo segmentation module accepts `.autoSaliency`, `.point(NormalizedPoint)`, and `.box(NormalizedRect)` prompts and returns a `SubjectMask` with normalized contour points, tight bounding box, and 15%-padded unmasked `croppedImage`
- [ ] Image encoder features are cached per still photo so subsequent point/box tap prompts execute without re-encoding the full image
- [ ] Still-photo inspection UI renders the glowing contour overlay of the active **Subject Mask** and lets the user tap any location or drag a box to re-segment and re-trigger a **Scan**
- [ ] Unit tests verify 15%-padded bounding box clamping at image edges and prompt-driven re-segmentation behavior
