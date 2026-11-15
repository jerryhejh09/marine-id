# Marine ID — Native Android (Phase 2)

This directory is reserved for the native Android application (`Kotlin` + `Jetpack Compose` + `LiteRT / TensorFlow Lite` + `Room` persistence).

## Planned Equivalence with iOS V1
- **Camera**: CameraX (`PreviewView`, `ImageAnalysis`, `ImageCapture`)
- **On-Device ML**: LiteRT (`Interpreter` / `ImageClassifier`) consuming `MarineSpeciesClassifier.tflite` exported from `/models`
- **Local Database**: Room SQLite database synced with `data/marine_species.json`
- **Geotagging**: `FusedLocationProviderClient` for offline sighting coordinates
