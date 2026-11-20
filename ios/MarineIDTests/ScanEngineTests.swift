import CoreGraphics
import Foundation
#if canImport(XCTest)
import XCTest
#endif

struct ScanEngineTests {
    static func runAll() throws {
        try testNegativeAnchorLeadingReturnsUnrecognized()
        try testNegativeAnchorTotalMassThresholdReturnsUnrecognized()
        try testSpeciesMatchAtAndAboveSixtyPercent()
        try testHigherRankFallbackToSharedGenus()
        try testHigherRankFallbackToSharedFamilyAcrossGenera()
        try testDiffuseProbabilitiesBelowThresholdsReturnUnrecognized()
        try testStarterModelIncludesNegativeAnchorsAndClassifiesSpecimens()
        print("✅ All ScanEngineTests passed")
    }

    static func testNegativeAnchorLeadingReturnsUnrecognized() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let engine = ScanEngine(catalog: catalog)

        // __neg_diver is the highest-scoring class in raw output (0.38 > 0.35)
        let rawProbs: [String: Double] = [
            "__neg_diver": 0.38,
            "amphiprion_ocellaris": 0.35,
            "amphiprion_percula": 0.27
        ]

        let scan = engine.evaluate(rawProbabilities: rawProbs, inferenceTimeMs: 4.2)
        try expectEqual(
            scan.outcome,
            .unrecognized(reason: .negativeAnchorDetected(anchorId: "__neg_diver", confidence: 0.38)),
            "Leading negative anchor must trigger .unrecognized(.negativeAnchorDetected)"
        )
        try expectEqual(scan.leadingNegativeAnchorId, "__neg_diver", "Tracks leading negative anchor ID")
    }

    static func testNegativeAnchorTotalMassThresholdReturnsUnrecognized() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let engine = ScanEngine(catalog: catalog)

        // No single negative anchor beats top marine species (0.35),
        // but total negative anchor probability mass is 0.22 + 0.19 = 0.41 >= 0.40
        let rawProbs: [String: Double] = [
            "amphiprion_ocellaris": 0.35,
            "__neg_gear": 0.22,
            "__neg_empty_water": 0.19,
            "amphiprion_percula": 0.24
        ]

        let scan = engine.evaluate(rawProbabilities: rawProbs)
        guard case .unrecognized(let reason) = scan.outcome,
              case .negativeAnchorMassExceeded(let totalMass) = reason else {
            throw TestError("Expected .unrecognized(.negativeAnchorMassExceeded), got \(scan.outcome)")
        }
        try expectTrue(abs(totalMass - 0.41) < 1e-6, "Total negative anchor mass should be 0.41")
    }

    static func testSpeciesMatchAtAndAboveSixtyPercent() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let engine = ScanEngine(catalog: catalog)

        // Exact 60% boundary on marine species
        let boundaryProbs: [String: Double] = [
            "amphiprion_ocellaris": 0.60,
            "amphiprion_percula": 0.25,
            "chelonia_mydas": 0.15
        ]
        let boundaryScan = engine.evaluate(rawProbabilities: boundaryProbs)
        guard case .speciesMatch(let top, let alternatives) = boundaryScan.outcome else {
            throw TestError("Expected .speciesMatch at 0.60 boundary, got \(boundaryScan.outcome)")
        }
        try expectEqual(top.taxon.id, "amphiprion_ocellaris", "Top candidate is amphiprion_ocellaris")
        try expectTrue(abs(top.confidence - 0.60) < 1e-6, "Top confidence is 0.60")
        try expectEqual(alternatives.count, 2, "Returns 2 runner-up alternatives")
        try expectEqual(alternatives.first?.taxon.id, "amphiprion_percula", "First runner-up is amphiprion_percula")

        // Normalization across marine classes when minor negative noise (0.10 < 0.40) is present:
        // Raw ocellaris = 0.558, marine sum = 0.90 -> normalized ocellaris = 0.558 / 0.90 = 0.62 >= 0.60
        let noisyProbs: [String: Double] = [
            "amphiprion_ocellaris": 0.558,
            "amphiprion_percula": 0.242,
            "chelonia_mydas": 0.10,
            "__neg_empty_water": 0.10
        ]
        let noisyScan = engine.evaluate(rawProbabilities: noisyProbs)
        guard case .speciesMatch(let normalizedTop, _) = noisyScan.outcome else {
            throw TestError("Expected .speciesMatch after normalizing out minor negative anchor noise, got \(noisyScan.outcome)")
        }
        try expectEqual(normalizedTop.taxon.id, "amphiprion_ocellaris", "Normalized top match is amphiprion_ocellaris")
        try expectTrue(abs(normalizedTop.confidence - 0.62) < 1e-4, "Normalized confidence is 0.62")
    }

    static func testHigherRankFallbackToSharedGenus() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let engine = ScanEngine(catalog: catalog)

        // Top-1 species is 0.34 (< 0.60), but 3 Amphiprion species sum to 0.34 + 0.12 + 0.08 = 0.54 (>= 0.50)
        let probs: [String: Double] = [
            "amphiprion_ocellaris": 0.34,
            "chelonia_mydas": 0.20,
            "amphiprion_percula": 0.12,
            "amphiprion_clarkii": 0.08,
            "rhincodon_typus": 0.26
        ]

        let scan = engine.evaluate(rawProbabilities: probs)
        guard case .higherRankFallback(let rankTaxon, let aggregatedConfidence, let members) = scan.outcome else {
            throw TestError("Expected .higherRankFallback for shared Genus Amphiprion, got \(scan.outcome)")
        }
        try expectEqual(rankTaxon.id, "genus_amphiprion", "Fallback binds to Genus Amphiprion")
        try expectEqual(rankTaxon.rank, .genus, "Fallback rank is .genus")
        try expectTrue(abs(aggregatedConfidence - 0.54) < 1e-6, "Aggregated genus confidence is 0.54")
        try expectEqual(
            members.map(\.taxon.id),
            ["amphiprion_ocellaris", "amphiprion_percula", "amphiprion_clarkii"],
            "Contributing genus member species are ordered by confidence"
        )
    }

    static func testHigherRankFallbackToSharedFamilyAcrossGenera() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let engine = ScanEngine(catalog: catalog)

        // Two reef sharks in Family Carcharhinidae but different Genera (Triaenodon vs Carcharhinus):
        // Neither genus reaches 0.50 (0.29 and 0.24), but Family Carcharhinidae sums to 0.53 (>= 0.50)
        let probs: [String: Double] = [
            "triaenodon_obesus": 0.29,
            "carcharhinus_melanopterus": 0.24,
            "chelonia_mydas": 0.25,
            "amphiprion_ocellaris": 0.22
        ]

        let scan = engine.evaluate(rawProbabilities: probs)
        guard case .higherRankFallback(let rankTaxon, let aggregatedConfidence, let members) = scan.outcome else {
            throw TestError("Expected .higherRankFallback for shared Family Carcharhinidae, got \(scan.outcome)")
        }
        try expectEqual(rankTaxon.id, "family_carcharhinidae", "Fallback binds to Family Carcharhinidae")
        try expectEqual(rankTaxon.rank, .family, "Fallback rank is .family")
        try expectTrue(abs(aggregatedConfidence - 0.53) < 1e-6, "Aggregated family confidence is 0.53")
        try expectEqual(
            members.map(\.taxon.id),
            ["triaenodon_obesus", "carcharhinus_melanopterus"],
            "Contributing family member species are returned in confidence order"
        )
    }

    static func testDiffuseProbabilitiesBelowThresholdsReturnUnrecognized() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let engine = ScanEngine(catalog: catalog)

        // Top species is 0.28 (< 0.60), and no genus or family reaches 0.50
        let probs: [String: Double] = [
            "amphiprion_ocellaris": 0.28,
            "chelonia_mydas": 0.25,
            "rhincodon_typus": 0.24,
            "hapalochlaena_lunulata": 0.23
        ]

        let scan = engine.evaluate(rawProbabilities: probs)
        guard case .unrecognized(let reason) = scan.outcome,
              case .belowConfidenceThreshold(let topConf) = reason else {
            throw TestError("Expected .unrecognized(.belowConfidenceThreshold), got \(scan.outcome)")
        }
        try expectTrue(abs(topConf - 0.28) < 1e-6, "Reports top marine confidence 0.28")

        // Top marine probability < 20% gate (even when 3 Amphiprion species sum to 0.19 + 0.18 + 0.17 = 0.54)
        let subFloorProbs: [String: Double] = [
            "amphiprion_ocellaris": 0.19,
            "amphiprion_percula": 0.18,
            "amphiprion_clarkii": 0.17
        ]
        let subFloorScan = engine.evaluate(rawProbabilities: subFloorProbs)
        guard case .unrecognized(let subReason) = subFloorScan.outcome,
              case .belowConfidenceThreshold(let subConf) = subReason else {
            throw TestError("Expected .unrecognized when top marine species is < 20%, got \(subFloorScan.outcome)")
        }
        try expectTrue(abs(subConf - 0.19) < 1e-6, "Reports top marine confidence 0.19 below 20% floor")
        try expectEqual(scan.hashValue, engine.evaluate(rawProbabilities: probs, inferenceTimeMs: 99.0).hashValue, "Equal ScanResults produce equal hashValues")
    }

    static func testStarterModelIncludesNegativeAnchorsAndClassifiesSpecimens() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let compiledModelURL = URL(fileURLWithPath: "models/weights/MarineSpeciesClassifier.mlmodelc")
        let engine = try ScanEngine(catalog: catalog, compiledModelURL: compiledModelURL)

        // 1. Verify negative anchor image (__neg_gear high-vis magenta RGB: 0.88, 0.12, 0.85) resolves to .unrecognized
        let gearImage = try makeSolidCGImage(red: 0.88, green: 0.12, blue: 0.85)
        let gearScan = engine.scan(cgImage: gearImage)
        guard case .unrecognized(let reason) = gearScan.outcome,
              case .negativeAnchorDetected(let anchorId, _) = reason else {
            throw TestError("Expected negative anchor detection for gear image, got \(gearScan.outcome)")
        }
        try expectEqual(anchorId, NegativeBackgroundAnchor.gear.rawValue, "Identifies __neg_gear anchor")

        // 2. Verify marine specimen color signature (amphiprion_ocellaris blend) resolves to .speciesMatch
        // amphiprion_ocellaris palette: ["#FF6B1A", "#FFFFFF"] -> 0.65 * (1, 0.4196, 0.102) + 0.35 * (1, 1, 1) = (1.0, 0.6227, 0.4163)
        let clownfishImage = try makeSolidCGImage(red: 1.0, green: 0.6227, blue: 0.4163)
        let clownfishScan = engine.scan(cgImage: clownfishImage)
        guard case .speciesMatch(let top, _) = clownfishScan.outcome else {
            throw TestError("Expected .speciesMatch for clownfish signature image, got \(clownfishScan.outcome)")
        }
        try expectEqual(top.taxon.id, "amphiprion_ocellaris", "CoreML model classifies clownfish signature as amphiprion_ocellaris")
        try expectTrue(top.confidence >= 0.60, "Top species confidence is >= 60%")
    }

    private static func makeSolidCGImage(red: Double, green: Double, blue: Double, size: Int = 64) throws -> CGImage {
        let r8 = UInt8(max(0, min(255, Int((red * 255.0).rounded()))))
        let g8 = UInt8(max(0, min(255, Int((green * 255.0).rounded()))))
        let b8 = UInt8(max(0, min(255, Int((blue * 255.0).rounded()))))
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        for idx in stride(from: 0, to: pixels.count, by: 4) {
            pixels[idx] = r8
            pixels[idx + 1] = g8
            pixels[idx + 2] = b8
            pixels[idx + 3] = 255
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &pixels,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: size * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), let cgImage = ctx.makeImage() else {
            throw TestError("Failed to create test CGImage")
        }
        return cgImage
    }
}

#if canImport(XCTest)
final class ScanEngineXCTests: XCTestCase {
    func testNegativeAnchorLeadingReturnsUnrecognized() throws {
        try ScanEngineTests.testNegativeAnchorLeadingReturnsUnrecognized()
    }

    func testNegativeAnchorTotalMassThresholdReturnsUnrecognized() throws {
        try ScanEngineTests.testNegativeAnchorTotalMassThresholdReturnsUnrecognized()
    }

    func testSpeciesMatchAtAndAboveSixtyPercent() throws {
        try ScanEngineTests.testSpeciesMatchAtAndAboveSixtyPercent()
    }

    func testHigherRankFallbackToSharedGenus() throws {
        try ScanEngineTests.testHigherRankFallbackToSharedGenus()
    }

    func testHigherRankFallbackToSharedFamilyAcrossGenera() throws {
        try ScanEngineTests.testHigherRankFallbackToSharedFamilyAcrossGenera()
    }

    func testDiffuseProbabilitiesBelowThresholdsReturnUnrecognized() throws {
        try ScanEngineTests.testDiffuseProbabilitiesBelowThresholdsReturnUnrecognized()
    }

    func testStarterModelIncludesNegativeAnchorsAndClassifiesSpecimens() throws {
        try ScanEngineTests.testStarterModelIncludesNegativeAnchorsAndClassifiesSpecimens()
    }
}
#endif
