# 0003. Use Meta SAM 2 Tiny for Still-Photo Subject Segmentation and Padded Box Cropping

For still photos (camera captures and photo library imports), we will run Meta's SAM 2 Tiny (`apple/coreml-sam2-tiny`) to segment the target marine organism, render a visual contour overlay, and feed a 15%-padded bounding-box crop of the original image—rather than a background-masked silhouette—into BioCLIP.

## Context and Trade-offs

Wide-angle underwater photos frequently contain small subjects (<15% of frame area) or multiple co-occurring species (e.g., clownfish in an anemone). Resizing the full frame to 224x224 destroys fine-grained morphological features.

However, zeroing out background pixels using the raw segmentation mask introduces sharp high-frequency edge artifacts across ViT patch boundaries and strips ecological context (such as host coral or anemone tentacles) that BioCLIP relies on. Using SAM 2 Tiny's mask to render UI feedback while cropping the unmasked original image to the mask's bounding box (+15% context margin) preserves natural patch statistics while concentrating the 224x224 input resolution on the selected organism.

Live camera preview frames bypass SAM 2 Tiny to preserve frame rate and battery life; SAM 2 Tiny's image encoder runs once per still photo, caching image embeddings so subsequent tap prompts execute via the lightweight prompt encoder and mask decoder (~10 ms).
