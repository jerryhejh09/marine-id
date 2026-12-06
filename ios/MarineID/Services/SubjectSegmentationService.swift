import CoreGraphics
import CoreML
import Foundation
import Vision
#if canImport(UIKit)
import UIKit
#endif

// MARK: - Normalized Geometry Primitives (ADR-0003)

struct NormalizedPoint: Equatable, Hashable, Codable {
    let x: Double
    let y: Double

    var clamped: NormalizedPoint {
        NormalizedPoint(
            x: max(0.0, min(1.0, x)),
            y: max(0.0, min(1.0, y))
        )
    }
}

struct NormalizedRect: Equatable, Hashable, Codable {
    let x: Double
    let y: Double
    let width: Double
    let height: Double

    var minX: Double { x }
    var minY: Double { y }
    var maxX: Double { x + width }
    var maxY: Double { y + height }
    var midX: Double { x + width * 0.5 }
    var midY: Double { y + height * 0.5 }

    /// Expands the bounding box by `marginFraction` (default +15% on each side) and clamps to [0, 1].
    func padded(by marginFraction: Double = 0.15) -> NormalizedRect {
        let dx = width * marginFraction
        let dy = height * marginFraction
        let clampedMinX = max(0.0, min(1.0, x - dx))
        let clampedMinY = max(0.0, min(1.0, y - dy))
        let clampedMaxX = max(clampedMinX, min(1.0, x + width + dx))
        let clampedMaxY = max(clampedMinY, min(1.0, y + height + dy))
        return NormalizedRect(
            x: clampedMinX,
            y: clampedMinY,
            width: clampedMaxX - clampedMinX,
            height: clampedMaxY - clampedMinY
        )
    }

    /// Expands the shorter pixel dimension using surrounding real image context so extreme
    /// wide/tall crops (e.g. a 3:1 Thresher Shark or Ribbon Eel) are never amputated or squashed
    /// when fed to a square 224x224 classifier.
    func expandedToNearSquare(
        imageWidth: Int,
        imageHeight: Int,
        maxAspectRatio: Double = 1.25
    ) -> NormalizedRect {
        let imgW = Double(max(1, imageWidth))
        let imgH = Double(max(1, imageHeight))
        var pxW = width * imgW
        var pxH = height * imgH
        let cx = midX * imgW
        let cy = midY * imgH

        if pxW > pxH * maxAspectRatio {
            pxH = min(imgH, pxW / maxAspectRatio)
        } else if pxH > pxW * maxAspectRatio {
            pxW = min(imgW, pxH / maxAspectRatio)
        }

        let newMinX = max(0.0, min(imgW - pxW, cx - pxW * 0.5))
        let newMinY = max(0.0, min(imgH - pxH, cy - pxH * 0.5))
        return NormalizedRect(
            x: newMinX / imgW,
            y: newMinY / imgH,
            width: min(1.0, pxW / imgW),
            height: min(1.0, pxH / imgH)
        )
    }

    func pixelRect(imageWidth: Int, imageHeight: Int) -> CGRect {
        let w = Double(max(1, imageWidth))
        let h = Double(max(1, imageHeight))
        let px = floor(max(0.0, min(1.0, x)) * w)
        let py = floor(max(0.0, min(1.0, y)) * h)
        let pw = max(1.0, ceil(min(1.0 - x, width) * w))
        let ph = max(1.0, ceil(min(1.0 - y, height) * h))
        let clampedW = min(pw, w - px)
        let clampedH = min(ph, h - py)
        return CGRect(x: px, y: py, width: max(1.0, clampedW), height: max(1.0, clampedH))
    }

    func isApproximatelyEqual(to other: NormalizedRect, tolerance: Double = 1e-6) -> Bool {
        abs(x - other.x) <= tolerance
            && abs(y - other.y) <= tolerance
            && abs(width - other.width) <= tolerance
            && abs(height - other.height) <= tolerance
    }
}

// MARK: - Segmentation Prompt & Subject Mask (GLOSSARY.md & ADR-0003)

enum SegmentationPrompt: Equatable, Hashable {
    case autoSaliency
    case point(NormalizedPoint)
    case box(NormalizedRect)

    var displayLabel: String {
        switch self {
        case .autoSaliency:
            return "Auto Saliency Mask"
        case .point(let pt):
            return String(format: "Point Prompt (%.0f%%, %.0f%%)", pt.x * 100, pt.y * 100)
        case .box:
            return "Box Prompt Mask"
        }
    }
}

enum SegmentationBackend: String, Equatable, Hashable {
    case sam2TinyCoreML = "SAM 2 Tiny (CoreML)"
    case visionSaliencyFallback = "Vision Spatial Segmentation"
}

struct SubjectMask: Identifiable, Equatable {
    let id: UUID
    let prompt: SegmentationPrompt
    let contourPoints: [NormalizedPoint]
    let tightBoundingBox: NormalizedRect
    let paddedCropBox: NormalizedRect
    let croppedCGImage: CGImage
    let confidence: Double
    let usedCachedImageEncoding: Bool
    let backend: SegmentationBackend
    let hasProminentSubject: Bool

    init(
        id: UUID = UUID(),
        prompt: SegmentationPrompt,
        contourPoints: [NormalizedPoint],
        tightBoundingBox: NormalizedRect,
        paddedCropBox: NormalizedRect,
        croppedCGImage: CGImage,
        confidence: Double = 0.92,
        usedCachedImageEncoding: Bool,
        backend: SegmentationBackend,
        hasProminentSubject: Bool = true
    ) {
        self.id = id
        self.prompt = prompt
        self.contourPoints = contourPoints
        self.tightBoundingBox = tightBoundingBox
        self.paddedCropBox = paddedCropBox
        self.croppedCGImage = croppedCGImage
        self.confidence = confidence
        self.usedCachedImageEncoding = usedCachedImageEncoding
        self.backend = backend
        self.hasProminentSubject = hasProminentSubject
    }

    #if canImport(UIKit)
    var croppedImage: UIImage {
        UIImage(cgImage: croppedCGImage)
    }
    #endif

    static func == (lhs: SubjectMask, rhs: SubjectMask) -> Bool {
        lhs.prompt == rhs.prompt
            && lhs.contourPoints == rhs.contourPoints
            && lhs.tightBoundingBox == rhs.tightBoundingBox
            && lhs.paddedCropBox == rhs.paddedCropBox
            && lhs.usedCachedImageEncoding == rhs.usedCachedImageEncoding
            && lhs.backend == rhs.backend
    }
}

enum SubjectSegmentationError: Error, LocalizedError {
    case invalidImage

    var errorDescription: String? {
        switch self {
        case .invalidImage:
            return "Unable to decode pixel buffer from still photo for Subject Mask segmentation."
        }
    }
}

// MARK: - Promptable Still-Photo Subject Segmentation Service

final class SubjectSegmentationService {
    static let shared = SubjectSegmentationService()
    static let defaultContextMarginFraction: Double = 0.15

    private struct GridCell {
        let r: Double
        let g: Double
        let b: Double
        let saliency: Double
    }

    private struct CachedImageEncoding {
        let cacheKey: String
        let imageWidth: Int
        let imageHeight: Int
        let gridWidth: Int
        let gridHeight: Int
        let backgroundRGB: (Double, Double, Double)
        let cells: [GridCell] // Row-major [gridHeight * gridWidth]
        let visionSalientRect: NormalizedRect?
        let sam2EncodedFeatures: MLFeatureProvider?
        let backend: SegmentationBackend
    }

    let contextMarginFraction: Double
    private let gridResolution: Int = 128
    private let cacheLock = NSLock()
    private var cachedEncoding: CachedImageEncoding?
    private var _imageEncoderRunCount: Int = 0
    private let sam2ImageEncoderModel: MLModel?
    private let sam2PromptEncoderModel: MLModel?
    private var sam2MaskDecoderModel: MLModel?
    private let sam2MaskDecoderURL: URL?
    private var didFallbackDecoderToCPU: Bool = false

    var imageEncoderRunCount: Int {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return _imageEncoderRunCount
    }

    init(
        contextMarginFraction: Double = SubjectSegmentationService.defaultContextMarginFraction,
        useSAM2CoreML: Bool = true,
        sam2EncoderURL: URL? = Bundle.main.url(forResource: "SAM2TinyImageEncoder", withExtension: "mlmodelc"),
        sam2PromptEncoderURL: URL? = Bundle.main.url(forResource: "SAM2TinyPromptEncoder", withExtension: "mlmodelc"),
        sam2MaskDecoderURL: URL? = Bundle.main.url(forResource: "SAM2TinyMaskDecoder", withExtension: "mlmodelc")
    ) {
        self.contextMarginFraction = contextMarginFraction
        self.sam2MaskDecoderURL = useSAM2CoreML ? sam2MaskDecoderURL : nil
        if useSAM2CoreML {
            let config = MLModelConfiguration()
            #if targetEnvironment(simulator)
            config.computeUnits = .cpuOnly
            self.didFallbackDecoderToCPU = true
            #else
            config.computeUnits = .all
            #endif
            self.sam2ImageEncoderModel = sam2EncoderURL.flatMap { try? MLModel(contentsOf: $0, configuration: config) }
            self.sam2PromptEncoderModel = sam2PromptEncoderURL.flatMap { try? MLModel(contentsOf: $0, configuration: config) }
            self.sam2MaskDecoderModel = sam2MaskDecoderURL.flatMap { try? MLModel(contentsOf: $0, configuration: config) }
        } else {
            self.sam2ImageEncoderModel = nil
            self.sam2PromptEncoderModel = nil
            self.sam2MaskDecoderModel = nil
        }
    }

    var activeBackend: SegmentationBackend {
        (sam2ImageEncoderModel != nil && sam2PromptEncoderModel != nil && sam2MaskDecoderModel != nil)
            ? .sam2TinyCoreML
            : .visionSaliencyFallback
    }

    func resetCache() {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        cachedEncoding = nil
        _imageEncoderRunCount = 0
    }

    #if canImport(UIKit)
    func segment(
        image: UIImage,
        prompt: SegmentationPrompt = .autoSaliency
    ) throws -> SubjectMask {
        guard let cgImage = Self.normalizedUpCGImage(from: image) else {
            throw SubjectSegmentationError.invalidImage
        }
        return try segment(cgImage: cgImage, prompt: prompt)
    }

    private static func normalizedUpCGImage(from image: UIImage) -> CGImage? {
        if image.imageOrientation == .up, let cg = image.cgImage {
            return cg
        }
        let size = image.size
        guard size.width > 0 && size.height > 0 else { return image.cgImage }
        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        let upright = renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
        return upright.cgImage
    }
    #endif

    func segment(
        cgImage: CGImage,
        prompt: SegmentationPrompt = .autoSaliency
    ) throws -> SubjectMask {
        guard cgImage.width > 0 && cgImage.height > 0 else {
            throw SubjectSegmentationError.invalidImage
        }

        let (encoding, usedCache) = try obtainOrEncodeImageFeatures(for: cgImage)
        let (rawMaskGrid, hasProminentSubject) = decodePromptMask(prompt: prompt, encoding: encoding)
        let activeMaskGrid = cleanAndExtractPrimaryMask(rawMaskGrid, width: encoding.gridWidth, height: encoding.gridHeight)
        let tightBox = computeTightBoundingBox(maskGrid: activeMaskGrid, encoding: encoding, fallbackPrompt: prompt)
        let paddedBox = tightBox.padded(by: contextMarginFraction)
        let contour = traceContourPolygon(maskGrid: activeMaskGrid, tightBox: tightBox, encoding: encoding)

        let classifierCropBox = paddedBox.expandedToNearSquare(
            imageWidth: cgImage.width,
            imageHeight: cgImage.height
        )
        let cropPixelRect = classifierCropBox.pixelRect(imageWidth: cgImage.width, imageHeight: cgImage.height)
        let croppedCG = cgImage.cropping(to: cropPixelRect) ?? cgImage

        return SubjectMask(
            prompt: prompt,
            contourPoints: contour,
            tightBoundingBox: tightBox,
            paddedCropBox: paddedBox,
            croppedCGImage: croppedCG,
            confidence: 0.94,
            usedCachedImageEncoding: usedCache,
            backend: encoding.backend,
            hasProminentSubject: hasProminentSubject
        )
    }

    // MARK: - Step 1: Cached Per-Photo Image Feature Encoding

    private func obtainOrEncodeImageFeatures(for cgImage: CGImage) throws -> (CachedImageEncoding, Bool) {
        let gw = gridResolution
        let gh = gridResolution
        var pixels = [UInt8](repeating: 0, count: gw * gh * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &pixels,
            width: gw,
            height: gh,
            bitsPerComponent: 8,
            bytesPerRow: gw * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw SubjectSegmentationError.invalidImage
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: gw, height: gh))

        // Compute deterministic fingerprint over image dimensions and sampled grid pixels
        var fingerprint: UInt64 = 1469598103934665603
        for idx in stride(from: 0, to: pixels.count, by: 16) {
            fingerprint ^= UInt64(pixels[idx])
            fingerprint = fingerprint &* 1099511628211
            fingerprint ^= UInt64(pixels[idx + 1])
            fingerprint = fingerprint &* 1099511628211
            fingerprint ^= UInt64(pixels[idx + 2])
            fingerprint = fingerprint &* 1099511628211
        }
        let key = "\(cgImage.width)x\(cgImage.height)_\(fingerprint)"

        cacheLock.lock()
        if let existing = cachedEncoding, existing.cacheKey == key {
            cacheLock.unlock()
            return (existing, true)
        }
        _imageEncoderRunCount += 1
        cacheLock.unlock()

        // 1. If SAM 2 Tiny Image Encoder CoreML model is bundled, execute it once and cache embeddings
        var sam2Features: MLFeatureProvider? = nil
        if let encoderModel = sam2ImageEncoderModel,
           let inputName = encoderModel.modelDescription.inputDescriptionsByName.keys.first,
           let featureVal = try? MLFeatureValue(cgImage: cgImage, pixelsWide: 1024, pixelsHigh: 1024, pixelFormatType: kCVPixelFormatType_32ARGB, options: nil),
           let provider = try? MLDictionaryFeatureProvider(dictionary: [inputName: featureVal]) {
            sam2Features = try? encoderModel.prediction(from: provider)
        }

        // 2. Run Apple Vision attention saliency as auto-prompt seed
        // On iOS Simulator, Vision's GPU/Espresso context fails unless routed to CPU compute device.
        var visionSalientBox: NormalizedRect? = nil
        let requestHandler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        let saliencyRequest = VNGenerateAttentionBasedSaliencyImageRequest()
        #if targetEnvironment(simulator)
        if #available(iOS 17.0, *) {
            for device in MLComputeDevice.allComputeDevices {
                if case .cpu = device {
                    saliencyRequest.setComputeDevice(device, for: .main)
                    break
                }
            }
        }
        #endif
        var saliencySucceeded = ((try? requestHandler.perform([saliencyRequest])) != nil)
        #if targetEnvironment(simulator)
        if !saliencySucceeded {
            let cpuFallbackReq = VNGenerateAttentionBasedSaliencyImageRequest()
            Self.enableLegacyCPUOnly(cpuFallbackReq)
            if (try? requestHandler.perform([cpuFallbackReq])) != nil,
               let obs = cpuFallbackReq.results?.first as? VNSaliencyImageObservation,
               let obj = obs.salientObjects?.max(by: { $0.confidence < $1.confidence }) {
                let vbox = obj.boundingBox
                visionSalientBox = NormalizedRect(
                    x: max(0.0, min(1.0, Double(vbox.minX))),
                    y: max(0.0, min(1.0, Double(1.0 - vbox.maxY))),
                    width: max(0.02, min(1.0, Double(vbox.width))),
                    height: max(0.02, min(1.0, Double(vbox.height)))
                )
                saliencySucceeded = false // already extracted above
            }
        }
        #endif
        if saliencySucceeded,
           let observation = saliencyRequest.results?.first as? VNSaliencyImageObservation,
           let primaryObject = observation.salientObjects?.max(by: { $0.confidence < $1.confidence }) {
            // Convert Vision bottom-left normalized boundingBox to top-left normalized coordinates
            let vbox = primaryObject.boundingBox
            visionSalientBox = NormalizedRect(
                x: max(0.0, min(1.0, Double(vbox.minX))),
                y: max(0.0, min(1.0, Double(1.0 - vbox.maxY))),
                width: max(0.02, min(1.0, Double(vbox.width))),
                height: max(0.02, min(1.0, Double(vbox.height)))
            )
        }

        // Estimate background water RGB from the outer perimeter ring
        var borderR = 0.0
        var borderG = 0.0
        var borderB = 0.0
        var borderCount = 0.0
        for y in 0..<gh {
            for x in 0..<gw where x == 0 || x == gw - 1 || y == 0 || y == gh - 1 {
                let offset = (y * gw + x) * 4
                borderR += Double(pixels[offset]) / 255.0
                borderG += Double(pixels[offset + 1]) / 255.0
                borderB += Double(pixels[offset + 2]) / 255.0
                borderCount += 1.0
            }
        }
        let bgRGB = (
            borderR / max(1.0, borderCount),
            borderG / max(1.0, borderCount),
            borderB / max(1.0, borderCount)
        )

        var cells: [GridCell] = []
        cells.reserveCapacity(gw * gh)
        for y in 0..<gh {
            for x in 0..<gw {
                let offset = (y * gw + x) * 4
                let r = Double(pixels[offset]) / 255.0
                let g = Double(pixels[offset + 1]) / 255.0
                let b = Double(pixels[offset + 2]) / 255.0
                var sal = Self.colorDistanceSq((r, g, b), bgRGB)
                // Boost saliency slightly if inside Apple Vision attention saliency box
                if let vbox = visionSalientBox {
                    let nx = (Double(x) + 0.5) / Double(gw)
                    let ny = (Double(y) + 0.5) / Double(gh)
                    if nx >= vbox.minX && nx <= vbox.maxX && ny >= vbox.minY && ny <= vbox.maxY && sal > 0.015 {
                        sal *= 1.15
                    }
                }
                cells.append(GridCell(r: r, g: g, b: b, saliency: sal))
            }
        }

        let encoding = CachedImageEncoding(
            cacheKey: key,
            imageWidth: cgImage.width,
            imageHeight: cgImage.height,
            gridWidth: gw,
            gridHeight: gh,
            backgroundRGB: bgRGB,
            cells: cells,
            visionSalientRect: visionSalientBox,
            sam2EncodedFeatures: sam2Features,
            backend: activeBackend
        )
        cacheLock.lock()
        cachedEncoding = encoding
        cacheLock.unlock()
        return (encoding, false)
    }

    // MARK: - Step 2: Lightweight Prompt Decoder (.autoSaliency, .point, .box)

    private func decodePromptMask(prompt: SegmentationPrompt, encoding: CachedImageEncoding) -> ([Bool], Bool) {
        if let sam2Features = encoding.sam2EncodedFeatures,
           let sam2Result = decodeSAM2PromptMask(prompt: prompt, encoding: encoding, imageFeatures: sam2Features) {
            return sam2Result
        }

        let gw = encoding.gridWidth
        let gh = encoding.gridHeight

        switch prompt {
        case .point(let rawPoint):
            let pt = rawPoint.clamped
            let seedX = min(gw - 1, max(0, Int((pt.x * Double(gw)).rounded(.down))))
            let seedY = min(gh - 1, max(0, Int((pt.y * Double(gh)).rounded(.down))))
            let seedCell = encoding.cells[seedY * gw + seedX]
            let seedRGB = (seedCell.r, seedCell.g, seedCell.b)

            // 8-connected region growing from the tapped point
            let toleranceSq = 0.055
            var visited = [Bool](repeating: false, count: gw * gh)
            var mask = [Bool](repeating: false, count: gw * gh)
            var queue: [(Int, Int)] = [(seedX, seedY)]
            visited[seedY * gw + seedX] = true

            var head = 0
            while head < queue.count {
                let (cx, cy) = queue[head]
                head += 1
                let idx = cy * gw + cx
                mask[idx] = true

                for dy in -1...1 {
                    for dx in -1...1 where !(dx == 0 && dy == 0) {
                        let nx = cx + dx
                        let ny = cy + dy
                        guard nx >= 0 && nx < gw && ny >= 0 && ny < gh else { continue }
                        let nIdx = ny * gw + nx
                        guard !visited[nIdx] else { continue }
                        visited[nIdx] = true

                        let neighbor = encoding.cells[nIdx]
                        let distToSeed = Self.colorDistanceSq((neighbor.r, neighbor.g, neighbor.b), seedRGB)
                        let distToBg = neighbor.saliency
                        if distToSeed <= toleranceSq && (seedCell.saliency <= 0.02 || distToSeed < distToBg) {
                            queue.append((nx, ny))
                        }
                    }
                }
            }
            return (mask, true)

        case .box(let rawBox):
            let minGX = min(gw - 1, max(0, Int(floor(rawBox.minX * Double(gw)))))
            let maxGX = min(gw - 1, max(minGX, Int(ceil(rawBox.maxX * Double(gw))) - 1))
            let minGY = min(gh - 1, max(0, Int(floor(rawBox.minY * Double(gh)))))
            let maxGY = min(gh - 1, max(minGY, Int(ceil(rawBox.maxY * Double(gh))) - 1))

            var mask = [Bool](repeating: false, count: gw * gh)
            let saliencyFloor = 0.025
            var activeCount = 0
            for y in minGY...maxGY {
                for x in minGX...maxGX {
                    let idx = y * gw + x
                    if encoding.cells[idx].saliency >= saliencyFloor {
                        mask[idx] = true
                        activeCount += 1
                    }
                }
            }

            // If box interior has low contrast against border, activate the central core of the box
            if activeCount == 0 {
                for y in minGY...maxGY {
                    for x in minGX...maxGX {
                        mask[y * gw + x] = true
                    }
                }
            }
            return (mask, true)

        case .autoSaliency:
            let saliencyFloor = 0.03
            var visited = [Bool](repeating: false, count: gw * gh)
            var bestComponent: [Int] = []
            var bestScore: Double = -1.0

            for y in 0..<gh {
                for x in 0..<gw {
                    let startIdx = y * gw + x
                    guard !visited[startIdx], encoding.cells[startIdx].saliency >= saliencyFloor else {
                        continue
                    }

                    var component: [Int] = []
                    var scoreSum = 0.0
                    var queue: [(Int, Int)] = [(x, y)]
                    visited[startIdx] = true
                    var head = 0

                    while head < queue.count {
                        let (cx, cy) = queue[head]
                        head += 1
                        let cIdx = cy * gw + cx
                        component.append(cIdx)
                        scoreSum += encoding.cells[cIdx].saliency

                        for dy in -1...1 {
                            for dx in -1...1 where !(dx == 0 && dy == 0) {
                                let nx = cx + dx
                                let ny = cy + dy
                                guard nx >= 0 && nx < gw && ny >= 0 && ny < gh else { continue }
                                let nIdx = ny * gw + nx
                                guard !visited[nIdx], encoding.cells[nIdx].saliency >= saliencyFloor else {
                                    continue
                                }
                                visited[nIdx] = true
                                queue.append((nx, ny))
                            }
                        }
                    }

                    if scoreSum > bestScore {
                        bestScore = scoreSum
                        bestComponent = component
                    }
                }
            }

            var mask = [Bool](repeating: false, count: gw * gh)
            let maxFloodCells = Int(Double(gw * gh) * 0.75)
            if !bestComponent.isEmpty && bestComponent.count <= maxFloodCells {
                for idx in bestComponent {
                    mask[idx] = true
                }
                return (mask, true)
            } else {
                // Diffuse scene with no clear foreground subject: return central window but flag no prominent subject
                let minX = Int(Double(gw) * 0.20)
                let maxX = Int(Double(gw) * 0.80)
                let minY = Int(Double(gh) * 0.20)
                let maxY = Int(Double(gh) * 0.80)
                for y in minY..<maxY {
                    for x in minX..<maxX {
                        mask[y * gw + x] = true
                    }
                }
                let isDiffuseFullFrame = bestComponent.count > maxFloodCells
                return (mask, !isDiffuseFullFrame)
            }
        }
    }

    // MARK: - Step 2B: CoreML SAM 2 Tiny Prompt Encoder + Mask Decoder

    private func decodeSAM2PromptMask(
        prompt: SegmentationPrompt,
        encoding: CachedImageEncoding,
        imageFeatures: MLFeatureProvider
    ) -> ([Bool], Bool)? {
        guard let promptEncoder = sam2PromptEncoderModel,
              sam2MaskDecoderModel != nil,
              let imageEmbedding = imageFeatures.featureValue(for: "image_embedding")?.multiArrayValue,
              let featsS0 = imageFeatures.featureValue(for: "feats_s0")?.multiArrayValue,
              let featsS1 = imageFeatures.featureValue(for: "feats_s1")?.multiArrayValue else {
            return nil
        }

        // Helper that runs SAM 2 Tiny PromptEncoder + MaskDecoder (~3ms) for a 2-token prompt in 1024x1024 space
        struct DecoderPassResult {
            let grid: [Bool]
            let score: Double
            let activeFraction: Double
            let topEdgeFraction: Double
            let centroidX: Int
            let centroidY: Int
        }

        func runDecoderPass(pts: [(Double, Double)], lbls: [Double], allowCPURetry: Bool = true) -> DecoderPassResult? {
            guard let activeMaskDecoder = sam2MaskDecoderModel,
                  let pointsArray = try? MLMultiArray(shape: [1, 2, 2], dataType: .float16),
                  let labelsArray = try? MLMultiArray(shape: [1, 2], dataType: .float16) else {
                return nil
            }
            pointsArray[[0, 0, 0] as [NSNumber]] = NSNumber(value: pts[0].0)
            pointsArray[[0, 0, 1] as [NSNumber]] = NSNumber(value: pts[0].1)
            pointsArray[[0, 1, 0] as [NSNumber]] = NSNumber(value: pts[1].0)
            pointsArray[[0, 1, 1] as [NSNumber]] = NSNumber(value: pts[1].1)
            labelsArray[[0, 0] as [NSNumber]] = NSNumber(value: lbls[0])
            labelsArray[[0, 1] as [NSNumber]] = NSNumber(value: lbls[1])

            guard let promptInput = try? MLDictionaryFeatureProvider(dictionary: [
                "points": MLFeatureValue(multiArray: pointsArray),
                "labels": MLFeatureValue(multiArray: labelsArray)
            ]),
            let promptOut = try? promptEncoder.prediction(from: promptInput),
            let sparseEmb = promptOut.featureValue(for: "sparse_embeddings")?.multiArrayValue,
            let denseEmb = promptOut.featureValue(for: "dense_embeddings")?.multiArrayValue,
            let decoderInput = try? MLDictionaryFeatureProvider(dictionary: [
                "image_embedding": MLFeatureValue(multiArray: imageEmbedding),
                "sparse_embedding": MLFeatureValue(multiArray: sparseEmb),
                "dense_embedding": MLFeatureValue(multiArray: denseEmb),
                "feats_s0": MLFeatureValue(multiArray: featsS0),
                "feats_s1": MLFeatureValue(multiArray: featsS1)
            ]),
            let decoderOut = try? activeMaskDecoder.prediction(from: decoderInput),
            let lowResMasks = decoderOut.featureValue(for: "low_res_masks")?.multiArrayValue,
            let scores = decoderOut.featureValue(for: "scores")?.multiArrayValue else {
                return nil
            }

            let gw = encoding.gridWidth
            let gh = encoding.gridHeight
            let totalCells = Double(gw * gh)

            struct MaskCandidate {
                let k: Int
                let score: Double
                let grid: [Bool]
                let activeFraction: Double
                let topEdgeFraction: Double
                let meanSaliency: Double
                let centroidX: Int
                let centroidY: Int
            }

            var candidates: [MaskCandidate] = []
            candidates.reserveCapacity(3)

            for k in 0..<3 {
                let s = scores[[0, k] as [NSNumber]].doubleValue
                var grid = [Bool](repeating: false, count: gw * gh)
                var activeCount = 0
                var topEdgeCount = 0
                var saliencySum = 0.0
                var sumX = 0
                var sumY = 0
                for y in 0..<gh {
                    let sy = min(255, Int((Double(y) + 0.5) / Double(gh) * 256.0))
                    for x in 0..<gw {
                        let sx = min(255, Int((Double(x) + 0.5) / Double(gw) * 256.0))
                        let logit = lowResMasks[[0, k, sy, sx] as [NSNumber]].doubleValue
                        if logit > 0.0 {
                            let idx = y * gw + x
                            grid[idx] = true
                            activeCount += 1
                            sumX += x
                            sumY += y
                            if y == 0 { topEdgeCount += 1 }
                            saliencySum += encoding.cells[idx].saliency
                        }
                    }
                }
                if activeCount > 0 {
                    candidates.append(MaskCandidate(
                        k: k,
                        score: s,
                        grid: grid,
                        activeFraction: Double(activeCount) / totalCells,
                        topEdgeFraction: Double(topEdgeCount) / Double(max(1, gw)),
                        meanSaliency: saliencySum / Double(activeCount),
                        centroidX: sumX / activeCount,
                        centroidY: sumY / activeCount
                    ))
                }
            }

            // Runtime self-healing: if GPU/ANE ever emits all-zero low_res_masks (0 positive logits across all 3 masks),
            // reload SAM2TinyMaskDecoder once on CPU (~3ms per decode) and retry immediately.
            if candidates.isEmpty && allowCPURetry && !didFallbackDecoderToCPU, let decURL = sam2MaskDecoderURL {
                cacheLock.lock()
                if !didFallbackDecoderToCPU {
                    let cpuConfig = MLModelConfiguration()
                    cpuConfig.computeUnits = .cpuOnly
                    if let cpuDecoder = try? MLModel(contentsOf: decURL, configuration: cpuConfig) {
                        self.sam2MaskDecoderModel = cpuDecoder
                        self.didFallbackDecoderToCPU = true
                    }
                }
                cacheLock.unlock()
                if didFallbackDecoderToCPU {
                    return runDecoderPass(pts: pts, lbls: lbls, allowCPURetry: false)
                }
            }

            let healthy = candidates.filter { cand in
                guard cand.activeFraction >= 0.01 && cand.activeFraction <= 0.85 && cand.score >= 0.15 else {
                    return false
                }
                if prompt == .autoSaliency && cand.topEdgeFraction > 0.35 && cand.meanSaliency < 0.05 {
                    return false
                }
                return true
            }

            if let best = healthy.max(by: { $0.score < $1.score }) {
                return DecoderPassResult(
                    grid: best.grid,
                    score: best.score,
                    activeFraction: best.activeFraction,
                    topEdgeFraction: best.topEdgeFraction,
                    centroidX: best.centroidX,
                    centroidY: best.centroidY
                )
            }
            if prompt != .autoSaliency, let fallback = candidates.max(by: { $0.score < $1.score }) {
                return DecoderPassResult(
                    grid: fallback.grid,
                    score: fallback.score,
                    activeFraction: fallback.activeFraction,
                    topEdgeFraction: fallback.topEdgeFraction,
                    centroidX: fallback.centroidX,
                    centroidY: fallback.centroidY
                )
            }
            return nil
        }

        switch prompt {
        case .point(let p):
            let cp = p.clamped
            guard let res = runDecoderPass(pts: [(cp.x * 1024.0, cp.y * 1024.0), (0.0, 0.0)], lbls: [1.0, -1.0]) else {
                return nil
            }
            return (res.grid, true)

        case .box(let b):
            guard let res = runDecoderPass(
                pts: [(b.minX * 1024.0, b.minY * 1024.0), (b.maxX * 1024.0, b.maxY * 1024.0)],
                lbls: [2.0, 3.0]
            ) else {
                return nil
            }
            return (res.grid, true)

        case .autoSaliency:
            let wideFallbackPts: [(Double, Double)] = [(102.4, 204.8), (921.6, 972.8)] // [0.10..0.90, 0.20..0.95] avoids top surface glare
            if let vbox = encoding.visionSalientRect, (vbox.width * vbox.height) <= 0.72 {
                if let primary = runDecoderPass(
                    pts: [(vbox.minX * 1024.0, vbox.minY * 1024.0), (vbox.maxX * 1024.0, vbox.maxY * 1024.0)],
                    lbls: [2.0, 3.0]
                ), primary.score >= 0.30 {
                    // Two-scale self-selection (~3ms): test a +25% expanded box to recover clipped fins/wings (e.g. lionfish),
                    // but adopt it ONLY when it still contains the primary subject's centroid, avoids top surface water,
                    // and achieves a strictly higher SAM 2 IoU confidence score.
                    let wideBox = vbox.padded(by: 0.25)
                    if let expanded = runDecoderPass(
                        pts: [(wideBox.minX * 1024.0, wideBox.minY * 1024.0), (wideBox.maxX * 1024.0, wideBox.maxY * 1024.0)],
                        lbls: [2.0, 3.0]
                    ) {
                        let centroidIdx = primary.centroidY * encoding.gridWidth + primary.centroidX
                        let containsPrimarySubject = centroidIdx >= 0 && centroidIdx < expanded.grid.count && expanded.grid[centroidIdx]
                        if containsPrimarySubject && expanded.topEdgeFraction <= 0.30 && expanded.score > primary.score + 0.03 {
                            return (expanded.grid, true)
                        }
                    }
                    return (primary.grid, true)
                }
                // Vision saliency box landed on surface water glare (low SAM 2 IoU); retry once with reef-zone box (~3ms)
                if let retry = runDecoderPass(pts: wideFallbackPts, lbls: [2.0, 3.0]) {
                    let isProminent = retry.score >= 0.42 && retry.activeFraction <= 0.85
                    return (retry.grid, isProminent)
                }
                return nil
            } else {
                guard let res = runDecoderPass(pts: [(143.4, 143.4), (880.6, 880.6)], lbls: [2.0, 3.0]) else {
                    return nil
                }
                let isProminent = res.score >= 0.42 && res.activeFraction <= 0.85
                return (res.grid, isProminent)
            }
        }
    }

    // MARK: - Step 3: Bounding Box & Glowing Contour Extraction

    private func computeTightBoundingBox(
        maskGrid: [Bool],
        encoding: CachedImageEncoding,
        fallbackPrompt: SegmentationPrompt
    ) -> NormalizedRect {
        let gw = encoding.gridWidth
        let gh = encoding.gridHeight
        var minX = gw
        var maxX = -1
        var minY = gh
        var maxY = -1

        for y in 0..<gh {
            for x in 0..<gw where maskGrid[y * gw + x] {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
            }
        }

        guard maxX >= minX && maxY >= minY else {
            switch fallbackPrompt {
            case .box(let box):
                return box
            case .point(let pt):
                let half = 0.15
                let x0 = max(0.0, min(1.0 - 2 * half, pt.x - half))
                let y0 = max(0.0, min(1.0 - 2 * half, pt.y - half))
                return NormalizedRect(x: x0, y: y0, width: 2 * half, height: 2 * half)
            case .autoSaliency:
                return NormalizedRect(x: 0.20, y: 0.20, width: 0.60, height: 0.60)
            }
        }

        let normMinX = Double(minX) / Double(gw)
        let normMinY = Double(minY) / Double(gh)
        let normMaxX = Double(maxX + 1) / Double(gw)
        let normMaxY = Double(maxY + 1) / Double(gh)

        // If prompt was .box, clamp tightBoundingBox strictly within the prompt box
        if case .box(let promptBox) = fallbackPrompt {
            let clampedX0 = max(promptBox.minX, normMinX)
            let clampedY0 = max(promptBox.minY, normMinY)
            let clampedX1 = min(promptBox.maxX, max(clampedX0 + 0.02, normMaxX))
            let clampedY1 = min(promptBox.maxY, max(clampedY0 + 0.02, normMaxY))
            return NormalizedRect(
                x: clampedX0,
                y: clampedY0,
                width: max(0.01, clampedX1 - clampedX0),
                height: max(0.01, clampedY1 - clampedY0)
            )
        }

        return NormalizedRect(
            x: normMinX,
            y: normMinY,
            width: max(0.02, normMaxX - normMinX),
            height: max(0.02, normMaxY - normMinY)
        )
    }

    @available(iOS, deprecated: 17.0)
    @available(macOS, deprecated: 14.0)
    private static func enableLegacyCPUOnly(_ request: VNRequest) {
        request.usesCPUOnly = true
    }

    private func cleanAndExtractPrimaryMask(_ rawGrid: [Bool], width gw: Int, height gh: Int) -> [Bool] {
        guard rawGrid.count == gw * gh, gw > 2, gh > 2 else { return rawGrid }

        // 1-step morphological closing (dilate -> erode on padded grid) to bridge 1-cell fin/branch gaps
        let pw = gw + 2
        let ph = gh + 2
        var padded = [Bool](repeating: false, count: pw * ph)
        for y in 0..<gh {
            for x in 0..<gw where rawGrid[y * gw + x] {
                padded[(y + 1) * pw + (x + 1)] = true
            }
        }

        var dilated = [Bool](repeating: false, count: pw * ph)
        for py in 1...gh {
            for px in 1...gw {
                var hit = false
                outer: for dy in -1...1 {
                    for dx in -1...1 {
                        if padded[(py + dy) * pw + (px + dx)] {
                            hit = true
                            break outer
                        }
                    }
                }
                dilated[py * pw + px] = hit
            }
        }

        var closed = [Bool](repeating: false, count: gw * gh)
        for py in 1...gh {
            for px in 1...gw where dilated[py * pw + px] {
                var allSet = true
                outer: for dy in -1...1 {
                    for dx in -1...1 {
                        // Treat out-of-image border as true only if original pixel was on the image edge
                        let ny = py + dy
                        let nx = px + dx
                        if ny >= 1 && ny <= gh && nx >= 1 && nx <= gw {
                            if !dilated[ny * pw + nx] {
                                allSet = false
                                break outer
                            }
                        }
                    }
                }
                if allSet || padded[py * pw + px] {
                    closed[(py - 1) * gw + (px - 1)] = true
                }
            }
        }

        // Keep the largest 8-connected foreground component so stray background islands never distort the contour or box
        var visited = [Bool](repeating: false, count: gw * gh)
        var bestComponent: [Int] = []
        var queue: [Int] = []
        queue.reserveCapacity(gw * gh / 4)

        for startIdx in 0..<(gw * gh) {
            guard closed[startIdx], !visited[startIdx] else { continue }
            queue.removeAll(keepingCapacity: true)
            queue.append(startIdx)
            visited[startIdx] = true
            var head = 0
            while head < queue.count {
                let idx = queue[head]
                head += 1
                let cx = idx % gw
                let cy = idx / gw
                for dy in -1...1 {
                    for dx in -1...1 where !(dx == 0 && dy == 0) {
                        let nx = cx + dx
                        let ny = cy + dy
                        guard nx >= 0 && nx < gw && ny >= 0 && ny < gh else { continue }
                        let nIdx = ny * gw + nx
                        if closed[nIdx] && !visited[nIdx] {
                            visited[nIdx] = true
                            queue.append(nIdx)
                        }
                    }
                }
            }
            if queue.count > bestComponent.count {
                bestComponent = queue
            }
        }

        guard !bestComponent.isEmpty else { return rawGrid }
        var primary = [Bool](repeating: false, count: gw * gh)
        for idx in bestComponent {
            primary[idx] = true
        }
        return primary
    }

    private func traceContourPolygon(
        maskGrid: [Bool],
        tightBox: NormalizedRect,
        encoding: CachedImageEncoding
    ) -> [NormalizedPoint] {
        let gw = encoding.gridWidth
        let gh = encoding.gridHeight
        let pw = gw + 2
        let ph = gh + 2
        var padded = [Bool](repeating: false, count: pw * ph)

        var startPX = -1
        var startPY = -1
        for y in 0..<gh {
            for x in 0..<gw where maskGrid[y * gw + x] {
                padded[(y + 1) * pw + (x + 1)] = true
                if startPX < 0 {
                    startPX = x + 1
                    startPY = y + 1
                }
            }
        }

        // Fallback rounded box if mask is empty
        guard startPX >= 1, startPY >= 1 else {
            return [
                NormalizedPoint(x: tightBox.minX, y: tightBox.minY),
                NormalizedPoint(x: tightBox.maxX, y: tightBox.minY),
                NormalizedPoint(x: tightBox.maxX, y: tightBox.maxY),
                NormalizedPoint(x: tightBox.minX, y: tightBox.maxY)
            ]
        }

        // Clockwise 8-neighborhood: 0=W, 1=NW, 2=N, 3=NE, 4=E, 5=SE, 6=S, 7=SW
        let dirs: [(Int, Int)] = [
            (-1, 0), (-1, -1), (0, -1), (1, -1),
            (1, 0), (1, 1), (0, 1), (-1, 1)
        ]

        var rawBoundary: [NormalizedPoint] = []
        rawBoundary.reserveCapacity(gw * 4)

        var cx = startPX
        var cy = startPY
        var backDir = 0 // Entered topmost-leftmost pixel from West (guaranteed background)
        let maxSteps = gw * gh * 2

        for step in 0..<maxSteps {
            rawBoundary.append(
                NormalizedPoint(
                    x: (Double(cx - 1) + 0.5) / Double(gw),
                    y: (Double(cy - 1) + 0.5) / Double(gh)
                ).clamped
            )

            var foundNext = false
            for offset in 1...8 {
                let d = (backDir + offset) % 8
                let nx = cx + dirs[d].0
                let ny = cy + dirs[d].1
                if padded[ny * pw + nx] {
                    let nextBackDir = (d % 2 == 0) ? ((d + 6) % 8) : ((d + 5) % 8)
                    cx = nx
                    cy = ny
                    backDir = nextBackDir
                    foundNext = true
                    break
                }
            }

            if !foundNext || (step > 0 && cx == startPX && cy == startPY && backDir == 0) {
                break
            }
        }

        guard rawBoundary.count >= 6 else {
            return [
                NormalizedPoint(x: tightBox.minX, y: tightBox.minY),
                NormalizedPoint(x: tightBox.maxX, y: tightBox.minY),
                NormalizedPoint(x: tightBox.maxX, y: tightBox.maxY),
                NormalizedPoint(x: tightBox.minX, y: tightBox.maxY)
            ]
        }

        // Smooth staircase grid jaggies with 2 closed-loop moving-average passes while preserving concavities
        var smoothed = rawBoundary
        for _ in 0..<2 {
            let n = smoothed.count
            var nextPass = [NormalizedPoint]()
            nextPass.reserveCapacity(n)
            for i in 0..<n {
                let prev = smoothed[(i - 1 + n) % n]
                let curr = smoothed[i]
                let next = smoothed[(i + 1) % n]
                nextPass.append(
                    NormalizedPoint(
                        x: 0.25 * prev.x + 0.50 * curr.x + 0.25 * next.x,
                        y: 0.25 * prev.y + 0.50 * curr.y + 0.25 * next.y
                    ).clamped
                )
            }
            smoothed = nextPass
        }

        // Uniformly subsample closed contour to at most 96 vertices for crisp SwiftUI path rendering
        let maxVertices = 96
        if smoothed.count <= maxVertices {
            return smoothed
        }
        var result: [NormalizedPoint] = []
        result.reserveCapacity(maxVertices)
        for i in 0..<maxVertices {
            let idx = Int((Double(i) / Double(maxVertices)) * Double(smoothed.count))
            result.append(smoothed[min(smoothed.count - 1, idx)])
        }
        return result
    }

    private static func colorDistanceSq(
        _ a: (Double, Double, Double),
        _ b: (Double, Double, Double)
    ) -> Double {
        let dr = a.0 - b.0
        let dg = a.1 - b.1
        let db = a.2 - b.2
        return dr * dr + dg * dg + db * db
    }
}
