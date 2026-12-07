import CoreGraphics
import CoreML
import Foundation
import ImageIO
import Vision

// MARK: - Negative Background Anchors (ADR-0002)

enum NegativeBackgroundAnchor: String, CaseIterable, Codable, Hashable, Identifiable {
    case diver = "__neg_diver"
    case gear = "__neg_gear"
    case emptyWater = "__neg_empty_water"
    case landObject = "__neg_land_object"

    static let prefix = "__neg_"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .diver:
            return "Diver or Human Subject · 潜水员或人像"
        case .gear:
            return "Dive Gear or Boat Deck · 潜水装备或船体"
        case .emptyWater:
            return "Open Water Background · 空旷水体背景"
        case .landObject:
            return "Non-Marine / Terrestrial Object · 非海洋物体"
        }
    }

    var shortLabel: String {
        switch self {
        case .diver: return "Diver / Human"
        case .gear: return "Dive Gear"
        case .emptyWater: return "Open Water"
        case .landObject: return "Land Object"
        }
    }

    static func isNegativeAnchor(_ identifier: String) -> Bool {
        identifier.hasPrefix(prefix)
    }
}

// MARK: - Scan Candidate & Three-State Outcome

struct TaxonCandidate: Identifiable, Hashable, Equatable {
    var id: String { taxon.id }
    let taxon: Taxon
    let confidence: Double
    let rank: Int

    var species: Taxon { taxon }

    var confidencePercentage: String {
        String(format: "%.1f%%", confidence * 100.0)
    }

    var asSpeciesPrediction: SpeciesPrediction {
        SpeciesPrediction(species: taxon, confidence: confidence, rank: rank)
    }
}

enum UnrecognizedReason: Equatable, Hashable {
    case negativeAnchorDetected(anchorId: String, confidence: Double)
    case negativeAnchorMassExceeded(totalNegativeProbability: Double)
    case belowConfidenceThreshold(topMarineConfidence: Double)
    case emptyObservations

    var userMessage: String {
        switch self {
        case .negativeAnchorDetected(let anchorId, _):
            if let anchor = NegativeBackgroundAnchor(rawValue: anchorId) {
                return "Detected non-organism scene (\(anchor.displayName)). Center a marine organism in the frame."
            }
            return "Detected background or non-marine subject. Center a marine organism in the frame."
        case .negativeAnchorMassExceeded:
            return "Background water or dive equipment dominates the frame. Move closer or tap the target organism."
        case .belowConfidenceThreshold:
            return "Confidence is too low for a reliable marine identification. Try a clearer angle or closer crop."
        case .emptyObservations:
            return "No visual classification observations available."
        }
    }
}

enum ScanOutcome: Equatable, Hashable {
    case speciesMatch(topCandidate: TaxonCandidate, alternatives: [TaxonCandidate])
    case higherRankFallback(rankTaxon: Taxon, aggregatedConfidence: Double, memberCandidates: [TaxonCandidate])
    case unrecognized(reason: UnrecognizedReason)
}

struct ScanResult: Equatable, Hashable, Identifiable {
    let id: UUID
    let outcome: ScanOutcome
    let rawTopCandidates: [TaxonCandidate]
    let negativeAnchorProbability: Double
    let leadingNegativeAnchorId: String?
    let inferenceTimeMs: Double

    init(
        id: UUID = UUID(),
        outcome: ScanOutcome,
        rawTopCandidates: [TaxonCandidate],
        negativeAnchorProbability: Double,
        leadingNegativeAnchorId: String?,
        inferenceTimeMs: Double = 0.0
    ) {
        self.id = id
        self.outcome = outcome
        self.rawTopCandidates = rawTopCandidates
        self.negativeAnchorProbability = negativeAnchorProbability
        self.leadingNegativeAnchorId = leadingNegativeAnchorId
        self.inferenceTimeMs = inferenceTimeMs
    }

    var isRecognizedMarineOrganism: Bool {
        switch outcome {
        case .speciesMatch, .higherRankFallback:
            return true
        case .unrecognized:
            return false
        }
    }

    var primaryTaxon: Taxon? {
        switch outcome {
        case .speciesMatch(let top, _):
            return top.taxon
        case .higherRankFallback(let rankTaxon, _, _):
            return rankTaxon
        case .unrecognized:
            return nil
        }
    }

    var primaryConfidence: Double {
        switch outcome {
        case .speciesMatch(let top, _):
            return top.confidence
        case .higherRankFallback(_, let aggregatedConfidence, _):
            return aggregatedConfidence
        case .unrecognized:
            return negativeAnchorProbability
        }
    }

    var primaryConfidencePercentage: String {
        String(format: "%.1f%%", primaryConfidence * 100.0)
    }

    var secondaryCandidates: [TaxonCandidate] {
        switch outcome {
        case .speciesMatch(_, let alternatives):
            return alternatives
        case .higherRankFallback(_, _, let members):
            return members
        case .unrecognized:
            return rawTopCandidates
        }
    }

    static func == (lhs: ScanResult, rhs: ScanResult) -> Bool {
        lhs.outcome == rhs.outcome
            && lhs.rawTopCandidates == rhs.rawTopCandidates
            && abs(lhs.negativeAnchorProbability - rhs.negativeAnchorProbability) < 1e-6
            && lhs.leadingNegativeAnchorId == rhs.leadingNegativeAnchorId
    }

    func hash(into hasher: inout Hasher) {
        hasher.combine(outcome)
        hasher.combine(rawTopCandidates)
        hasher.combine(Int((negativeAnchorProbability * 1_000_000).rounded()))
        hasher.combine(leadingNegativeAnchorId)
    }
}

typealias Scan = ScanResult

// MARK: - Three-State Scan Engine

struct ScanEngine {
    static let defaultSpeciesMatchThreshold: Double = 0.60
    static let defaultHigherRankFallbackThreshold: Double = 0.50
    static let defaultNegativeAnchorMassThreshold: Double = 0.40
    static let defaultMinimumTopMarineProbabilityThreshold: Double = 0.20
    static let defaultTopAggregationCount: Int = 10

    let catalog: SpeciesCatalogService
    let speciesMatchThreshold: Double
    let higherRankFallbackThreshold: Double
    let negativeAnchorMassThreshold: Double
    let minimumTopMarineProbabilityThreshold: Double
    let topAggregationCount: Int
    private let vnModel: VNCoreMLModel?
    private let usesStarterColorPrototypeROI: Bool

    init(
        catalog: SpeciesCatalogService = .shared,
        vnModel: VNCoreMLModel? = nil,
        usesStarterColorPrototypeROI: Bool = true,
        speciesMatchThreshold: Double = ScanEngine.defaultSpeciesMatchThreshold,
        higherRankFallbackThreshold: Double = ScanEngine.defaultHigherRankFallbackThreshold,
        negativeAnchorMassThreshold: Double = ScanEngine.defaultNegativeAnchorMassThreshold,
        minimumTopMarineProbabilityThreshold: Double = ScanEngine.defaultMinimumTopMarineProbabilityThreshold,
        topAggregationCount: Int = ScanEngine.defaultTopAggregationCount
    ) {
        self.catalog = catalog
        self.vnModel = vnModel
        self.usesStarterColorPrototypeROI = usesStarterColorPrototypeROI
        self.speciesMatchThreshold = speciesMatchThreshold
        self.higherRankFallbackThreshold = higherRankFallbackThreshold
        self.negativeAnchorMassThreshold = negativeAnchorMassThreshold
        self.minimumTopMarineProbabilityThreshold = minimumTopMarineProbabilityThreshold
        self.topAggregationCount = topAggregationCount
    }

    init(
        catalog: SpeciesCatalogService = .shared,
        compiledModelURL: URL,
        speciesMatchThreshold: Double = ScanEngine.defaultSpeciesMatchThreshold,
        higherRankFallbackThreshold: Double = ScanEngine.defaultHigherRankFallbackThreshold,
        negativeAnchorMassThreshold: Double = ScanEngine.defaultNegativeAnchorMassThreshold,
        minimumTopMarineProbabilityThreshold: Double = ScanEngine.defaultMinimumTopMarineProbabilityThreshold,
        topAggregationCount: Int = ScanEngine.defaultTopAggregationCount
    ) throws {
        let config = MLModelConfiguration()
        #if targetEnvironment(simulator)
        config.computeUnits = .cpuOnly
        #else
        config.computeUnits = .all
        #endif
        let mlModel = try MLModel(contentsOf: compiledModelURL, configuration: config)
        let userMeta = mlModel.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        let isStarter = (userMeta?["backbone_arch"] == nil)
        let visionModel = try VNCoreMLModel(for: mlModel)
        self.init(
            catalog: catalog,
            vnModel: visionModel,
            usesStarterColorPrototypeROI: isStarter,
            speciesMatchThreshold: speciesMatchThreshold,
            higherRankFallbackThreshold: higherRankFallbackThreshold,
            negativeAnchorMassThreshold: negativeAnchorMassThreshold,
            minimumTopMarineProbabilityThreshold: minimumTopMarineProbabilityThreshold,
            topAggregationCount: topAggregationCount
        )
    }

    func evaluate(
        observations: [VNClassificationObservation],
        inferenceTimeMs: Double = 0.0,
        isUserPrompted: Bool = false
    ) -> ScanResult {
        var rawProbabilities: [String: Double] = [:]
        for obs in observations {
            let prob = Double(obs.confidence)
            if prob > 0 {
                rawProbabilities[obs.identifier] = prob
            }
        }
        return evaluate(
            rawProbabilities: rawProbabilities,
            inferenceTimeMs: inferenceTimeMs,
            isUserPrompted: isUserPrompted
        )
    }

    private func runSingleViewClassification(
        vnModel: VNCoreMLModel,
        cgImage: CGImage,
        orientation: CGImagePropertyOrientation
    ) -> [String: Double] {
        var observations: [VNClassificationObservation] = []
        let request = VNCoreMLRequest(model: vnModel) { req, _ in
            if let results = req.results as? [VNClassificationObservation] {
                observations = results
            }
        }
        // scaleFit keeps the whole organism (e.g. a Thresher Shark's tail) inside the 224x224 input
        // instead of center-cropping it away.
        request.imageCropAndScaleOption = .scaleFit
        if usesStarterColorPrototypeROI {
            request.regionOfInterest = CGRect(x: 0.15, y: 0.15, width: 0.70, height: 0.70)
        }
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
        try? handler.perform([request])

        var probs: [String: Double] = [:]
        for obs in observations {
            let p = Double(obs.confidence)
            if p > 0 {
                probs[obs.identifier] = p
            }
        }
        return probs
    }

    /// Lightweight Gray-World / red-channel underwater color restoration (matching training TTA View 2).
    /// Returns nil if the photo is already color-balanced so strobed macro photos skip redundant work.
    static func restoreUnderwaterColor(
        _ cgImage: CGImage,
        strength: Double = 0.45
    ) -> CGImage? {
        let targetSize = 224
        var pixels = [UInt8](repeating: 0, count: targetSize * targetSize * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &pixels,
            width: targetSize,
            height: targetSize,
            bitsPerComponent: 8,
            bytesPerRow: targetSize * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }
        ctx.interpolationQuality = .medium
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: targetSize, height: targetSize))

        let pixelCount = targetSize * targetSize
        var rSum = 0.0
        var gSum = 0.0
        var bSum = 0.0
        for i in stride(from: 0, to: pixelCount * 4, by: 4) {
            rSum += Double(pixels[i])
            gSum += Double(pixels[i + 1])
            bSum += Double(pixels[i + 2])
        }
        let n = Double(pixelCount)
        let rMean = rSum / n
        let gMean = gSum / n
        let bMean = bSum / n
        let gray = (rMean + gMean + bMean) / 3.0
        guard gray >= 5.0 else { return nil }

        let rGain = min(1.55, max(0.85, gray / max(rMean, 8.0)))
        let gGain = min(1.55, max(0.85, gray / max(gMean, 8.0)))
        let bGain = min(1.55, max(0.85, gray / max(bMean, 8.0)))

        // Skip View 2 if image is already neutral/strobed
        let spread = max(rGain, max(gGain, bGain)) - min(rGain, min(gGain, bGain))
        guard spread > 0.08 else { return nil }

        let effR = 1.0 + strength * (rGain - 1.0)
        let effG = 1.0 + strength * (gGain - 1.0)
        let effB = 1.0 + strength * (bGain - 1.0)

        for i in stride(from: 0, to: pixelCount * 4, by: 4) {
            pixels[i] = UInt8(min(255.0, max(0.0, Double(pixels[i]) * effR)))
            pixels[i + 1] = UInt8(min(255.0, max(0.0, Double(pixels[i + 1]) * effG)))
            pixels[i + 2] = UInt8(min(255.0, max(0.0, Double(pixels[i + 2]) * effB)))
        }
        return ctx.makeImage()
    }

    func scan(
        cgImage: CGImage,
        orientation: CGImagePropertyOrientation = .up,
        isUserPrompted: Bool = false
    ) -> ScanResult {
        let start = CFAbsoluteTimeGetCurrent()
        if let vnModel = vnModel {
            let probs1 = runSingleViewClassification(
                vnModel: vnModel,
                cgImage: cgImage,
                orientation: orientation
            )
            if !probs1.isEmpty {
                var fusedProbs = probs1
                // Dual-view underwater TTA: blend original crop (60%) + red-channel restored view (40%)
                if !usesStarterColorPrototypeROI,
                   let restored = Self.restoreUnderwaterColor(cgImage, strength: 0.45) {
                    let probs2 = runSingleViewClassification(
                        vnModel: vnModel,
                        cgImage: restored,
                        orientation: .up
                    )
                    if !probs2.isEmpty {
                        var combined: [String: Double] = [:]
                        let allKeys = Set(probs1.keys).union(probs2.keys)
                        for key in allKeys {
                            combined[key] = 0.60 * (probs1[key] ?? 0.0) + 0.40 * (probs2[key] ?? 0.0)
                        }
                        fusedProbs = combined
                    }
                }
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                return evaluate(
                    rawProbabilities: fusedProbs,
                    inferenceTimeMs: elapsedMs,
                    isUserPrompted: isUserPrompted
                )
            }
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        let rawProbs = Self.computeColorPrototypeProbabilities(for: cgImage, catalog: catalog)
        return evaluate(
            rawProbabilities: rawProbs,
            inferenceTimeMs: elapsedMs,
            isUserPrompted: isUserPrompted
        )
    }

    static func computeColorPrototypeProbabilities(
        for cgImage: CGImage,
        catalog: SpeciesCatalogService
    ) -> [String: Double] {
        let sampleSize = 16
        var pixels = [UInt8](repeating: 0, count: sampleSize * sampleSize * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &pixels,
            width: sampleSize,
            height: sampleSize,
            bitsPerComponent: 8,
            bytesPerRow: sampleSize * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return [:]
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: sampleSize, height: sampleSize))

        var rSum = 0.0
        var gSum = 0.0
        var bSum = 0.0
        var totalPixels = 0.0
        for y in 3..<13 {
            for x in 3..<13 {
                let idx = (y * sampleSize + x) * 4
                rSum += Double(pixels[idx]) / 255.0
                gSum += Double(pixels[idx + 1]) / 255.0
                bSum += Double(pixels[idx + 2]) / 255.0
                totalPixels += 1.0
            }
        }
        let meanR = rSum / totalPixels
        let meanG = gSum / totalPixels
        let meanB = bSum / totalPixels

        let tau = 120.0
        var logits: [String: Double] = [:]

        for (idx, sp) in catalog.allSpecies.enumerated() {
            let c1 = rgbUnit(fromHex: sp.colorPalette.first ?? "#0077BE")
            let c2 = sp.colorPalette.count > 1 ? rgbUnit(fromHex: sp.colorPalette[1]) : c1
            let tr = 0.65 * c1.0 + 0.35 * c2.0
            let tg = 0.65 * c1.1 + 0.35 * c2.1
            let tb = 0.65 * c1.2 + 0.35 * c2.2
            let distSq = (meanR - tr) * (meanR - tr) + (meanG - tg) * (meanG - tg) + (meanB - tb) * (meanB - tb)
            logits[sp.id] = -tau * distSq + 0.05 * cos(Double(idx) * 0.7)
        }

        let negativePrototypes: [(String, (Double, Double, Double))] = [
            (NegativeBackgroundAnchor.diver.rawValue, (0.04, 0.04, 0.04)),
            (NegativeBackgroundAnchor.gear.rawValue, (0.88, 0.12, 0.85)),
            (NegativeBackgroundAnchor.emptyWater.rawValue, (0.01, 0.92, 0.18)),
            (NegativeBackgroundAnchor.landObject.rawValue, (0.55, 0.92, 0.08))
        ]
        for (aIdx, (anchorId, proto)) in negativePrototypes.enumerated() {
            let distSq = (meanR - proto.0) * (meanR - proto.0) + (meanG - proto.1) * (meanG - proto.1) + (meanB - proto.2) * (meanB - proto.2)
            logits[anchorId] = -tau * distSq - 0.02 * Double(aIdx)
        }

        guard let maxLogit = logits.values.max() else { return [:] }
        var expValues: [String: Double] = [:]
        var expSum = 0.0
        for (k, v) in logits {
            let e = exp(v - maxLogit)
            expValues[k] = e
            expSum += e
        }
        guard expSum > 0 else { return [:] }
        return expValues.mapValues { $0 / expSum }
    }

    private static func rgbUnit(fromHex hex: String) -> (Double, Double, Double) {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var int: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&int)
        guard cleaned.count == 6 else { return (0.0, 0.5, 0.8) }
        let r = Double((int >> 16) & 0xFF) / 255.0
        let g = Double((int >> 8) & 0xFF) / 255.0
        let b = Double(int & 0xFF) / 255.0
        return (r, g, b)
    }

    func evaluate(
        rawProbabilities: [String: Double],
        inferenceTimeMs: Double = 0.0,
        isUserPrompted: Bool = false
    ) -> ScanResult {
        guard !rawProbabilities.isEmpty else {
            return ScanResult(
                outcome: .unrecognized(reason: .emptyObservations),
                rawTopCandidates: [],
                negativeAnchorProbability: 0.0,
                leadingNegativeAnchorId: nil,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        var negativeEntries: [(id: String, prob: Double)] = []
        var rawMarineEntries: [(taxon: Taxon, prob: Double)] = []

        for (identifier, probability) in rawProbabilities where probability > 0 {
            if NegativeBackgroundAnchor.isNegativeAnchor(identifier) {
                negativeEntries.append((id: identifier, prob: probability))
            } else if let taxon = catalog.taxon(forId: identifier), taxon.rank == .species {
                rawMarineEntries.append((taxon: taxon, prob: probability))
            }
        }

        negativeEntries.sort { $0.prob > $1.prob }
        rawMarineEntries.sort {
            if abs($0.prob - $1.prob) > 1e-9 {
                return $0.prob > $1.prob
            }
            return $0.taxon.id < $1.taxon.id
        }

        let totalNegativeProb = negativeEntries.reduce(0.0) { $0 + $1.prob }
        let leadingNegative = negativeEntries.first
        let topRawMarineProb = rawMarineEntries.first?.prob ?? 0.0
        let rawMarineSum = rawMarineEntries.reduce(0.0) { $0 + $1.prob }

        // Normalize across marine species against the non-negative probability budget
        let normalizationDenominator: Double
        if totalNegativeProb > 0 && rawMarineSum > 0 {
            normalizationDenominator = max(rawMarineSum, 1.0 - totalNegativeProb)
        } else {
            normalizationDenominator = max(rawMarineSum, 1.0)
        }

        let normalizedMarineCandidates: [TaxonCandidate] = rawMarineEntries
            .prefix(topAggregationCount)
            .enumerated()
            .map { index, entry in
                TaxonCandidate(
                    taxon: entry.taxon,
                    confidence: min(1.0, entry.prob / normalizationDenominator),
                    rank: index + 1
                )
            }

        // Gate 1A: Highest-scoring class in raw output is a Negative Background Anchor.
        // When the user explicitly tapped/boxed an organism (e.g. a macro ray eye close-up),
        // require overwhelming negative dominance so close-up textures are not falsely killed as divers.
        let effectiveNegMassThreshold = isUserPrompted ? max(negativeAnchorMassThreshold, 0.85) : negativeAnchorMassThreshold
        if let leadingNeg = leadingNegative,
           leadingNeg.prob >= topRawMarineProb,
           (!isUserPrompted || leadingNeg.prob >= 0.85) {
            return ScanResult(
                outcome: .unrecognized(
                    reason: .negativeAnchorDetected(anchorId: leadingNeg.id, confidence: leadingNeg.prob)
                ),
                rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNeg.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        // Gate 1B: Total probability mass on negative anchors reaches/exceeds threshold
        if totalNegativeProb >= effectiveNegMassThreshold {
            return ScanResult(
                outcome: .unrecognized(
                    reason: .negativeAnchorMassExceeded(totalNegativeProbability: totalNegativeProb)
                ),
                rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNegative?.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        guard let topCandidate = normalizedMarineCandidates.first else {
            return ScanResult(
                outcome: .unrecognized(reason: .emptyObservations),
                rawTopCandidates: [],
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNegative?.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        // Gate 1C: Top marine probability below minimum floor (< 20%)
        if topCandidate.confidence + 1e-9 < minimumTopMarineProbabilityThreshold {
            return ScanResult(
                outcome: .unrecognized(
                    reason: .belowConfidenceThreshold(topMarineConfidence: topCandidate.confidence)
                ),
                rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNegative?.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        // Gate 2: Species Match Gate (normalized top-1 marine species confidence >= 60%)
        if topCandidate.confidence + 1e-9 >= speciesMatchThreshold {
            let alternatives = Array(normalizedMarineCandidates.dropFirst().prefix(4))
            return ScanResult(
                outcome: .speciesMatch(topCandidate: topCandidate, alternatives: alternatives),
                rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNegative?.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        // Gate 3: Higher-Rank Fallback Gate (aggregate top-10 candidates by shared Genus first, then Family)
        var genusBuckets: [String: (sum: Double, members: [TaxonCandidate])] = [:]
        var familyBuckets: [String: (sum: Double, members: [TaxonCandidate])] = [:]

        for candidate in normalizedMarineCandidates {
            let genusId = candidate.taxon.taxonomy.genusTaxonId
            var gBucket = genusBuckets[genusId] ?? (sum: 0.0, members: [])
            gBucket.sum += candidate.confidence
            gBucket.members.append(candidate)
            genusBuckets[genusId] = gBucket

            let familyId = candidate.taxon.taxonomy.familyTaxonId
            var fBucket = familyBuckets[familyId] ?? (sum: 0.0, members: [])
            fBucket.sum += candidate.confidence
            fBucket.members.append(candidate)
            familyBuckets[familyId] = fBucket
        }

        let bestGenus = genusBuckets.max { lhs, rhs in
            if abs(lhs.value.sum - rhs.value.sum) > 1e-9 {
                return lhs.value.sum < rhs.value.sum
            }
            return lhs.key > rhs.key
        }
        if let bestGenus = bestGenus,
           bestGenus.value.sum + 1e-9 >= higherRankFallbackThreshold,
           let genusTaxon = catalog.taxon(forId: bestGenus.key) {
            return ScanResult(
                outcome: .higherRankFallback(
                    rankTaxon: genusTaxon,
                    aggregatedConfidence: min(1.0, bestGenus.value.sum),
                    memberCandidates: bestGenus.value.members
                ),
                rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNegative?.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        let bestFamily = familyBuckets.max { lhs, rhs in
            if abs(lhs.value.sum - rhs.value.sum) > 1e-9 {
                return lhs.value.sum < rhs.value.sum
            }
            return lhs.key > rhs.key
        }
        if let bestFamily = bestFamily,
           bestFamily.value.sum + 1e-9 >= higherRankFallbackThreshold,
           let familyTaxon = catalog.taxon(forId: bestFamily.key) {
            return ScanResult(
                outcome: .higherRankFallback(
                    rankTaxon: familyTaxon,
                    aggregatedConfidence: min(1.0, bestFamily.value.sum),
                    memberCandidates: bestFamily.value.members
                ),
                rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
                negativeAnchorProbability: totalNegativeProb,
                leadingNegativeAnchorId: leadingNegative?.id,
                inferenceTimeMs: inferenceTimeMs
            )
        }

        // Gate 4: Below both species and higher-rank thresholds
        return ScanResult(
            outcome: .unrecognized(
                reason: .belowConfidenceThreshold(topMarineConfidence: topCandidate.confidence)
            ),
            rawTopCandidates: Array(normalizedMarineCandidates.prefix(5)),
            negativeAnchorProbability: totalNegativeProb,
            leadingNegativeAnchorId: leadingNegative?.id,
            inferenceTimeMs: inferenceTimeMs
        )
    }
}
