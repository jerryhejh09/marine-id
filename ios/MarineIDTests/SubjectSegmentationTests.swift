import CoreGraphics
import Foundation
#if canImport(XCTest)
import XCTest
#endif

struct SubjectSegmentationTests {
    static func runAll() throws {
        try testPaddedBoundingBoxCalculationAndEdgeClamping()
        try testAutoSaliencyProducesContourAndUnmaskedPaddedCrop()
        try testCachedImageEncodingAndMultiSpeciesPointAndBoxReSegmentation()
        try testDiffuseSceneFlagsNoProminentSubjectUntilUserBoxSelect()
        try testConcaveCoralContourTracesInteriorNotchInsteadOfStarHull()
        print("✅ All SubjectSegmentationTests passed")
    }

    static func testPaddedBoundingBoxCalculationAndEdgeClamping() throws {
        // 1. Interior bounding box: [0.30, 0.40, 0.20, 0.20] + 15% margin on each side (0.03)
        let interior = NormalizedRect(x: 0.30, y: 0.40, width: 0.20, height: 0.20)
        let paddedInterior = interior.padded(by: 0.15)
        try expectTrue(abs(paddedInterior.x - 0.27) < 1e-6, "Interior padded minX is 0.27")
        try expectTrue(abs(paddedInterior.y - 0.37) < 1e-6, "Interior padded minY is 0.37")
        try expectTrue(abs(paddedInterior.width - 0.26) < 1e-6, "Interior padded width is 0.26")
        try expectTrue(abs(paddedInterior.height - 0.26) < 1e-6, "Interior padded height is 0.26")

        // 2. Top-left & bottom-right edge clamping: [0.02, 0.82, 0.30, 0.16] + 15% margin (dx=0.045, dy=0.024)
        // minX = max(0, 0.02 - 0.045) = 0.0; maxX = min(1, 0.32 + 0.045) = 0.365
        // minY = max(0, 0.82 - 0.024) = 0.796; maxY = min(1, 0.98 + 0.024) = 1.0
        let edgeBox = NormalizedRect(x: 0.02, y: 0.82, width: 0.30, height: 0.16)
        let paddedEdge = edgeBox.padded(by: 0.15)
        try expectTrue(abs(paddedEdge.x - 0.0) < 1e-6, "Clamps minX to 0.0 at left edge")
        try expectTrue(abs(paddedEdge.width - 0.365) < 1e-6, "Right side expands to 0.365")
        try expectTrue(abs(paddedEdge.y - 0.796) < 1e-6, "Top side expands to 0.796")
        try expectTrue(abs((paddedEdge.y + paddedEdge.height) - 1.0) < 1e-6, "Clamps maxY to 1.0 at bottom edge")
    }

    static func testAutoSaliencyProducesContourAndUnmaskedPaddedCrop() throws {
        let service = SubjectSegmentationService()
        // 200x200 dark water background with a salient clownfish patch in [60..140, 60..140] (normalized 0.30..0.70)
        let image = try makeMultiSpeciesImage(
            width: 200,
            height: 200,
            patches: [
                (rect: CGRect(x: 60, y: 60, width: 80, height: 80), rgb: (1.0, 0.6227, 0.4163))
            ]
        )

        let mask = try service.segment(cgImage: image, prompt: .autoSaliency)
        try expectEqual(mask.prompt, .autoSaliency, "Records autoSaliency prompt")
        try expectEqual(mask.usedCachedImageEncoding, false, "First segmentation on image runs encoder")
        try expectEqual(service.imageEncoderRunCount, 1, "Image encoder executed once")
        try expectTrue(mask.contourPoints.count >= 8, "Generates closed contour overlay polygon points")

        // Verify tight bounding box locates the central organism (~0.30..0.70)
        try expectTrue(mask.tightBoundingBox.x >= 0.22 && mask.tightBoundingBox.x <= 0.38, "Tight box minX near 0.30")
        try expectTrue(mask.tightBoundingBox.width >= 0.32 && mask.tightBoundingBox.width <= 0.50, "Tight box width near 0.40")

        // Verify paddedCropBox is 15% larger than tightBoundingBox and croppedCGImage preserves unmasked pixels
        let expectedPadded = mask.tightBoundingBox.padded(by: 0.15)
        try expectEqual(mask.paddedCropBox, expectedPadded, "paddedCropBox equals 15%-padded tightBoundingBox")
        try expectTrue(mask.croppedCGImage.width > Int(Double(image.width) * mask.tightBoundingBox.width), "Cropped image includes 15% context margin")
    }

    static func testCachedImageEncodingAndMultiSpeciesPointAndBoxReSegmentation() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let scanEngine = try ScanEngine(
            catalog: catalog,
            compiledModelURL: URL(fileURLWithPath: "models/weights/MarineSpeciesClassifier.mlmodelc")
        )
        let segmentationService = SubjectSegmentationService()

        // Organism A (top-left: 20..76, 20..76): amphiprion_ocellaris (1.0, 0.6227, 0.4163)
        // Organism B (bottom-right: 124..180, 124..180): chelonia_mydas (#4E6E4E / #B89B5E -> 0.65*(0.3059,0.4314,0.3059) + 0.35*(0.7216,0.6078,0.3686) = (0.4514, 0.4931, 0.3278))
        let multiSpeciesImage = try makeMultiSpeciesImage(
            width: 200,
            height: 200,
            patches: [
                (rect: CGRect(x: 20, y: 20, width: 56, height: 56), rgb: (1.0, 0.6227, 0.4163)),
                (rect: CGRect(x: 124, y: 124, width: 56, height: 56), rgb: (0.4514, 0.4931, 0.3278))
            ]
        )

        // Step 1: Initial auto-saliency pass encodes image once
        let initialMask = try segmentationService.segment(cgImage: multiSpeciesImage, prompt: .autoSaliency)
        try expectEqual(initialMask.usedCachedImageEncoding, false, "Initial pass encodes image")
        try expectEqual(segmentationService.imageEncoderRunCount, 1, "Encoder run count is 1")

        // Step 2: Point prompt on top-left organism (0.24, 0.24) reuses cached image encoding and isolates Organism A
        let topLeftMask = try segmentationService.segment(
            cgImage: multiSpeciesImage,
            prompt: .point(NormalizedPoint(x: 0.24, y: 0.24))
        )
        try expectEqual(topLeftMask.usedCachedImageEncoding, true, "Point prompt reuses cached image encoding")
        try expectEqual(segmentationService.imageEncoderRunCount, 1, "Encoder run count stays 1")
        try expectTrue(topLeftMask.tightBoundingBox.x < 0.30 && topLeftMask.tightBoundingBox.y < 0.30, "Top-left point prompt bounds top-left organism")
        try expectTrue(topLeftMask.tightBoundingBox.x + topLeftMask.tightBoundingBox.width < 0.55, "Excludes bottom-right organism")

        let scanA = scanEngine.scan(cgImage: topLeftMask.croppedCGImage)
        guard case .speciesMatch(let topA, _) = scanA.outcome else {
            throw TestError("Expected .speciesMatch for cropped Organism A, got \(scanA.outcome)")
        }
        try expectEqual(topA.taxon.id, "amphiprion_ocellaris", "Cropped top-left organism identifies as Ocellaris Clownfish")

        // Step 3: Point prompt on bottom-right organism (0.76, 0.76) reuses cached image encoding and isolates Organism B
        let bottomRightMask = try segmentationService.segment(
            cgImage: multiSpeciesImage,
            prompt: .point(NormalizedPoint(x: 0.76, y: 0.76))
        )
        try expectEqual(bottomRightMask.usedCachedImageEncoding, true, "Second point prompt reuses cached image encoding")
        try expectEqual(segmentationService.imageEncoderRunCount, 1, "Encoder run count stays 1")
        try expectTrue(bottomRightMask.tightBoundingBox.x > 0.50 && bottomRightMask.tightBoundingBox.y > 0.50, "Bottom-right point prompt bounds bottom-right organism")

        let scanB = scanEngine.scan(cgImage: bottomRightMask.croppedCGImage)
        guard case .speciesMatch(let topB, _) = scanB.outcome else {
            throw TestError("Expected .speciesMatch for cropped Organism B, got \(scanB.outcome)")
        }
        try expectEqual(topB.taxon.id, "chelonia_mydas", "Cropped bottom-right organism identifies as Green Sea Turtle")

        // Step 4: Box prompt around bottom-right organism [0.55, 0.55, 0.40, 0.40] reuses cache and isolates Organism B
        let boxMask = try segmentationService.segment(
            cgImage: multiSpeciesImage,
            prompt: .box(NormalizedRect(x: 0.55, y: 0.55, width: 0.40, height: 0.40))
        )
        try expectEqual(boxMask.usedCachedImageEncoding, true, "Box prompt reuses cached image encoding")
        try expectEqual(segmentationService.imageEncoderRunCount, 1, "Encoder run count stays 1 after box prompt")
        try expectTrue(boxMask.tightBoundingBox.x >= 0.55 && boxMask.tightBoundingBox.y >= 0.55, "Box prompt constrains tightBoundingBox within prompt rectangle")
    }

    static func testDiffuseSceneFlagsNoProminentSubjectUntilUserBoxSelect() throws {
        // Diffuse coral-reef scene: blue perimeter border + >85% interior textured reef (>75% flood-fill)
        let width = 128
        let height = 128
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 4
                let isBorder = x < 3 || x >= width - 3 || y < 3 || y >= height - 3
                if isBorder {
                    pixels[idx] = 10
                    pixels[idx + 1] = 85
                    pixels[idx + 2] = 145
                } else {
                    pixels[idx] = 175
                    pixels[idx + 1] = 135
                    pixels[idx + 2] = 95
                }
            }
        }
        guard let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), let cgImage = ctx.makeImage() else {
            throw TestError("Failed to synthesize diffuse test CGImage")
        }

        let service = SubjectSegmentationService(useSAM2CoreML: false)
        let autoMask = try service.segment(cgImage: cgImage, prompt: .autoSaliency)
        try expectTrue(!autoMask.hasProminentSubject, "Diffuse scene covering >75% should set hasProminentSubject = false")

        let boxMask = try service.segment(
            cgImage: cgImage,
            prompt: .box(NormalizedRect(x: 0.25, y: 0.25, width: 0.50, height: 0.50))
        )
        try expectTrue(boxMask.hasProminentSubject, "Explicit user box prompt should always set hasProminentSubject = true")
    }

    static func testConcaveCoralContourTracesInteriorNotchInsteadOfStarHull() throws {
        // Synthesize a U-shaped branching coral: left branch [0.20..0.35, 0.20..0.80],
        // right branch [0.65..0.80, 0.20..0.80], base [0.20..0.80, 0.65..0.80].
        // Deep concave water bay in the top-middle [0.40..0.60, 0.20..0.60].
        let uCoral = try makeMultiSpeciesImage(
            width: 200,
            height: 200,
            patches: [
                (rect: CGRect(x: 40, y: 40, width: 30, height: 120), rgb: (0.95, 0.55, 0.30)),
                (rect: CGRect(x: 130, y: 40, width: 30, height: 120), rgb: (0.95, 0.55, 0.30)),
                (rect: CGRect(x: 40, y: 130, width: 120, height: 30), rgb: (0.95, 0.55, 0.30))
            ]
        )
        let service = SubjectSegmentationService(useSAM2CoreML: false)
        let mask = try service.segment(cgImage: uCoral, prompt: .autoSaliency)
        try expectTrue(mask.contourPoints.count >= 24, "Boundary tracer produces detailed contour vertices")
        // Verify contour dips deep into the concave central notch (x in 0.44..0.56 with y > 0.55)
        let hasDeepNotchVertex = mask.contourPoints.contains { pt in
            pt.x >= 0.44 && pt.x <= 0.56 && pt.y >= 0.55 && pt.y <= 0.72
        }
        try expectTrue(hasDeepNotchVertex, "Moore-Neighbor contour traces deep into the concave bay between coral branches")
    }

    private static func makeMultiSpeciesImage(
        width: Int,
        height: Int,
        patches: [(rect: CGRect, rgb: (Double, Double, Double))]
    ) throws -> CGImage {
        // Dark deep-water background: (0.02, 0.11, 0.20)
        let bgR = UInt8(5)
        let bgG = UInt8(28)
        let bgB = UInt8(51)
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let offset = (y * width + x) * 4
                pixels[offset] = bgR
                pixels[offset + 1] = bgG
                pixels[offset + 2] = bgB
                pixels[offset + 3] = 255
            }
        }

        for patch in patches {
            let r8 = UInt8(max(0, min(255, Int((patch.rgb.0 * 255.0).rounded()))))
            let g8 = UInt8(max(0, min(255, Int((patch.rgb.1 * 255.0).rounded()))))
            let b8 = UInt8(max(0, min(255, Int((patch.rgb.2 * 255.0).rounded()))))
            let minX = max(0, Int(patch.rect.minX))
            let maxX = min(width, Int(patch.rect.maxX))
            let minY = max(0, Int(patch.rect.minY))
            let maxY = min(height, Int(patch.rect.maxY))
            for y in minY..<maxY {
                for x in minX..<maxX {
                    let offset = (y * width + x) * 4
                    pixels[offset] = r8
                    pixels[offset + 1] = g8
                    pixels[offset + 2] = b8
                    pixels[offset + 3] = 255
                }
            }
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), let cgImage = ctx.makeImage() else {
            throw TestError("Failed to synthesize multi-species test CGImage")
        }
        return cgImage
    }
}

#if canImport(XCTest)
final class SubjectSegmentationXCTests: XCTestCase {
    func testPaddedBoundingBoxCalculationAndEdgeClamping() throws {
        try SubjectSegmentationTests.testPaddedBoundingBoxCalculationAndEdgeClamping()
    }

    func testAutoSaliencyProducesContourAndUnmaskedPaddedCrop() throws {
        try SubjectSegmentationTests.testAutoSaliencyProducesContourAndUnmaskedPaddedCrop()
    }

    func testCachedImageEncodingAndMultiSpeciesPointAndBoxReSegmentation() throws {
        try SubjectSegmentationTests.testCachedImageEncodingAndMultiSpeciesPointAndBoxReSegmentation()
    }
}
#endif
