import CoreML
import Foundation
import UIKit
import Vision

final class VisionClassifierService: ObservableObject {
    static let shared = VisionClassifierService()

    @Published private(set) var latestScan: ScanResult?
    @Published private(set) var activeSubjectMask: SubjectMask?
    @Published private(set) var topPredictions: [SpeciesPrediction] = []
    @Published private(set) var lastInferenceTimeMs: Double = 0.0
    @Published private(set) var isModelLoaded: Bool = false
    @Published private(set) var modelStatusMessage: String = "Initializing CoreML..."

    private var vnModel: VNCoreMLModel?
    private var usesStarterColorPrototypeROI: Bool = true
    private let catalog: SpeciesCatalogService
    private let segmentationService: SubjectSegmentationService
    private let visionQueue = DispatchQueue(label: "com.marineid.vision.inference", qos: .userInitiated)
    private var lastFrameTimestamp: CFAbsoluteTime = 0
    private let minFrameInterval: CFAbsoluteTime = 0.25 // ~4 FPS throttle for live camera

    init(
        catalog: SpeciesCatalogService = .shared,
        segmentationService: SubjectSegmentationService = .shared
    ) {
        self.catalog = catalog
        self.segmentationService = segmentationService
        loadCoreMLModel()
    }

    var scanEngine: ScanEngine {
        ScanEngine(
            catalog: catalog,
            vnModel: vnModel,
            usesStarterColorPrototypeROI: usesStarterColorPrototypeROI
        )
    }

    private func loadCoreMLModel() {
        let config = MLModelConfiguration()
        config.computeUnits = .all

        if let compiledURL = Bundle.main.url(forResource: "MarineSpeciesClassifier", withExtension: "mlmodelc"),
           let mlModel = try? MLModel(contentsOf: compiledURL, configuration: config),
           let visionModel = try? VNCoreMLModel(for: mlModel) {
            let userMeta = mlModel.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
            self.usesStarterColorPrototypeROI = (userMeta?["backbone_arch"] == nil)
            self.vnModel = visionModel
            self.isModelLoaded = true
            self.modelStatusMessage = self.usesStarterColorPrototypeROI
                ? "Starter CoreML Ready (Marine Taxa + Negative Anchors)"
                : "BioCLIP ViT-B/16 CoreML Ready (Marine Taxa + Negative Anchors)"
            return
        }

        if let rawURL = Bundle.main.url(forResource: "MarineSpeciesClassifier", withExtension: "mlmodel"),
           let compiledURL = try? MLModel.compileModel(at: rawURL),
           let mlModel = try? MLModel(contentsOf: compiledURL, configuration: config),
           let visionModel = try? VNCoreMLModel(for: mlModel) {
            self.vnModel = visionModel
            self.isModelLoaded = true
            self.modelStatusMessage = "On-Device CoreML Compiled & Ready"
            return
        }

        self.isModelLoaded = false
        self.modelStatusMessage = "Fallback Color-Prototype Scan Engine Active"
    }

    func classifyLiveFrame(pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation = .up) {
        let now = CFAbsoluteTimeGetCurrent()
        guard now - lastFrameTimestamp >= minFrameInterval else { return }
        lastFrameTimestamp = now

        visionQueue.async { [weak self] in
            guard let self = self else { return }
            let start = CFAbsoluteTimeGetCurrent()

            if let vnModel = self.vnModel {
                let request = VNCoreMLRequest(model: vnModel) { [weak self] request, _ in
                    let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                    self?.handleVisionObservations(request.results, elapsedMs: elapsedMs)
                }
                request.imageCropAndScaleOption = .centerCrop
                let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
                try? handler.perform([request])
            }
        }
    }

    func segmentAndScanImage(
        _ image: UIImage,
        prompt: SegmentationPrompt = .autoSaliency,
        completion: ((SubjectMask?, ScanResult) -> Void)? = nil
    ) {
        visionQueue.async { [weak self] in
            guard let self = self else { return }
            let start = CFAbsoluteTimeGetCurrent()
            let mask = try? self.segmentationService.segment(image: image, prompt: prompt)
            if prompt == .autoSaliency, let mask, !mask.hasProminentSubject {
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                let skippedScan = ScanResult(
                    outcome: .unrecognized(reason: .belowConfidenceThreshold(topMarineConfidence: 0.0)),
                    rawTopCandidates: [],
                    negativeAnchorProbability: 0.0,
                    leadingNegativeAnchorId: nil,
                    inferenceTimeMs: elapsedMs
                )
                self.publishScanAndMask(skippedScan, mask: mask, completion: completion)
                return
            }
            let targetCGImage = mask?.croppedCGImage ?? image.cgImage

            guard let cgImage = targetCGImage else {
                let emptyScan = self.scanEngine.evaluate(rawProbabilities: [:], inferenceTimeMs: 0.0)
                self.publishScanAndMask(emptyScan, mask: nil, completion: completion)
                return
            }

            let scanResult = self.scanEngine.scan(cgImage: cgImage)
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let timedScan = ScanResult(
                id: scanResult.id,
                outcome: scanResult.outcome,
                rawTopCandidates: scanResult.rawTopCandidates,
                negativeAnchorProbability: scanResult.negativeAnchorProbability,
                leadingNegativeAnchorId: scanResult.leadingNegativeAnchorId,
                inferenceTimeMs: elapsedMs
            )
            self.publishScanAndMask(timedScan, mask: mask, completion: completion)
        }
    }

    func scanImage(
        _ image: UIImage,
        prompt: SegmentationPrompt = .autoSaliency,
        completion: ((ScanResult) -> Void)? = nil
    ) {
        segmentAndScanImage(image, prompt: prompt) { _, scanResult in
            completion?(scanResult)
        }
    }

    func classifyImage(_ image: UIImage, completion: (([SpeciesPrediction]) -> Void)? = nil) {
        scanImage(image) { scanResult in
            let predictions = scanResult.rawTopCandidates.map(\.asSpeciesPrediction)
            completion?(predictions)
        }
    }

    func evaluateSimulatedProbabilities(
        _ rawProbabilities: [String: Double],
        inferenceTimeMs: Double = 2.4,
        completion: ((ScanResult) -> Void)? = nil
    ) {
        let scanResult = scanEngine.evaluate(rawProbabilities: rawProbabilities, inferenceTimeMs: inferenceTimeMs)
        publishScanResult(scanResult, completion: completion)
    }

    private func handleVisionObservations(_ results: [Any]?, elapsedMs: Double) {
        let scanResult = evaluateObservations(results, fallbackImage: nil, elapsedMs: elapsedMs)
        publishScanResult(scanResult, completion: nil)
    }

    private func evaluateObservations(
        _ results: [Any]?,
        fallbackImage: CGImage?,
        elapsedMs: Double
    ) -> ScanResult {
        if let observations = results as? [VNClassificationObservation], !observations.isEmpty {
            return scanEngine.evaluate(observations: observations, inferenceTimeMs: elapsedMs)
        }
        if let cgImage = fallbackImage {
            let rawProbs = ScanEngine.computeColorPrototypeProbabilities(for: cgImage, catalog: catalog)
            return scanEngine.evaluate(rawProbabilities: rawProbs, inferenceTimeMs: elapsedMs)
        }
        return scanEngine.evaluate(rawProbabilities: [:], inferenceTimeMs: elapsedMs)
    }

    private func publishScanResult(_ scanResult: ScanResult, completion: ((ScanResult) -> Void)?) {
        let predictions = scanResult.rawTopCandidates.map(\.asSpeciesPrediction)
        DispatchQueue.main.async {
            self.latestScan = scanResult
            self.topPredictions = predictions
            self.lastInferenceTimeMs = scanResult.inferenceTimeMs
            completion?(scanResult)
        }
    }

    private func publishScanAndMask(
        _ scanResult: ScanResult,
        mask: SubjectMask?,
        completion: ((SubjectMask?, ScanResult) -> Void)?
    ) {
        let predictions = scanResult.rawTopCandidates.map(\.asSpeciesPrediction)
        DispatchQueue.main.async {
            self.activeSubjectMask = mask
            self.latestScan = scanResult
            self.topPredictions = predictions
            self.lastInferenceTimeMs = scanResult.inferenceTimeMs
            completion?(mask, scanResult)
        }
    }
}
