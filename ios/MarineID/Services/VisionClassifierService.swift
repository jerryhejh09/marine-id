import CoreML
import Foundation
import UIKit
import Vision

final class VisionClassifierService: ObservableObject {
    static let shared = VisionClassifierService()

    @Published private(set) var latestScan: ScanResult?
    @Published private(set) var topPredictions: [SpeciesPrediction] = []
    @Published private(set) var lastInferenceTimeMs: Double = 0.0
    @Published private(set) var isModelLoaded: Bool = false
    @Published private(set) var modelStatusMessage: String = "Initializing CoreML..."

    private var vnModel: VNCoreMLModel?
    private let catalog: SpeciesCatalogService
    private let visionQueue = DispatchQueue(label: "com.marineid.vision.inference", qos: .userInitiated)
    private var lastFrameTimestamp: CFAbsoluteTime = 0
    private let minFrameInterval: CFAbsoluteTime = 0.25 // ~4 FPS throttle for live camera

    init(catalog: SpeciesCatalogService = .shared) {
        self.catalog = catalog
        loadCoreMLModel()
    }

    var scanEngine: ScanEngine {
        ScanEngine(catalog: catalog, vnModel: vnModel)
    }

    private func loadCoreMLModel() {
        let config = MLModelConfiguration()
        config.computeUnits = .all

        if let compiledURL = Bundle.main.url(forResource: "MarineSpeciesClassifier", withExtension: "mlmodelc"),
           let mlModel = try? MLModel(contentsOf: compiledURL, configuration: config),
           let visionModel = try? VNCoreMLModel(for: mlModel) {
            self.vnModel = visionModel
            self.isModelLoaded = true
            self.modelStatusMessage = "On-Device CoreML Ready (Marine Taxa + Negative Anchors)"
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

    func scanImage(_ image: UIImage, completion: ((ScanResult) -> Void)? = nil) {
        visionQueue.async { [weak self] in
            guard let self = self else { return }
            let start = CFAbsoluteTimeGetCurrent()

            if let vnModel = self.vnModel, let cgImage = image.cgImage {
                let request = VNCoreMLRequest(model: vnModel) { [weak self] request, _ in
                    guard let self = self else { return }
                    let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                    let scanResult = self.evaluateObservations(request.results, fallbackImage: cgImage, elapsedMs: elapsedMs)
                    self.publishScanResult(scanResult, completion: completion)
                }
                request.imageCropAndScaleOption = .centerCrop
                let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
                do {
                    try handler.perform([request])
                } catch {
                    let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                    let rawProbs = ScanEngine.computeColorPrototypeProbabilities(for: cgImage, catalog: self.catalog)
                    let scanResult = self.scanEngine.evaluate(rawProbabilities: rawProbs, inferenceTimeMs: elapsedMs)
                    self.publishScanResult(scanResult, completion: completion)
                }
            } else if let cgImage = image.cgImage {
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                let rawProbs = ScanEngine.computeColorPrototypeProbabilities(for: cgImage, catalog: self.catalog)
                let scanResult = self.scanEngine.evaluate(rawProbabilities: rawProbs, inferenceTimeMs: elapsedMs)
                self.publishScanResult(scanResult, completion: completion)
            } else {
                let emptyScan = self.scanEngine.evaluate(rawProbabilities: [:], inferenceTimeMs: 0.0)
                self.publishScanResult(emptyScan, completion: completion)
            }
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
}
