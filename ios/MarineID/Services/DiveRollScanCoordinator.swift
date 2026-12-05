import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
#if canImport(UIKit)
import UIKit
#endif

struct DiveRollItem: Identifiable {
    let id: UUID
    let rawImageData: Data
    let cgImage: CGImage
    let exifMetadata: PhotoEXIFMetadata
    var subjectMask: SubjectMask?
    var scanResult: ScanResult
    var selectedTaxon: Taxon?
    var selectedConfidence: Double
    var identificationSource: IdentificationSource
    var isSelectedForLogging: Bool
    var notes: String

    init(
        id: UUID = UUID(),
        rawImageData: Data,
        cgImage: CGImage,
        exifMetadata: PhotoEXIFMetadata,
        subjectMask: SubjectMask?,
        scanResult: ScanResult,
        selectedTaxon: Taxon?,
        selectedConfidence: Double,
        identificationSource: IdentificationSource,
        isSelectedForLogging: Bool,
        notes: String = ""
    ) {
        self.id = id
        self.rawImageData = rawImageData
        self.cgImage = cgImage
        self.exifMetadata = exifMetadata
        self.subjectMask = subjectMask
        self.scanResult = scanResult
        self.selectedTaxon = selectedTaxon
        self.selectedConfidence = selectedConfidence
        self.identificationSource = identificationSource
        self.isSelectedForLogging = isSelectedForLogging
        self.notes = notes
    }

    #if canImport(UIKit)
    var fullUIImage: UIImage {
        UIImage(cgImage: cgImage)
    }

    var thumbnailUIImage: UIImage {
        subjectMask?.croppedImage ?? fullUIImage
    }
    #endif
}

enum DiveRollScanCoordinator {
    static func processBatch(
        photoDataItems: [Data],
        catalog: SpeciesCatalogService = .shared,
        scanEngine: ScanEngine? = nil,
        segmentationService: SubjectSegmentationService = .shared
    ) -> [DiveRollItem] {
        let activeEngine = scanEngine ?? ScanEngine(catalog: catalog)
        var results: [DiveRollItem] = []
        results.reserveCapacity(photoDataItems.count)

        for data in photoDataItems {
            guard let cgImage = decodeUprightCGImage(from: data) else { continue }
            let exif = EXIFExtractor.extractMetadata(from: data)
            let mask = try? segmentationService.segment(cgImage: cgImage, prompt: .autoSaliency)
            let cropCG = mask?.croppedCGImage ?? cgImage
            let rawScan = activeEngine.scan(cgImage: cropCG)
            let scan: ScanResult
            if let mask, !mask.hasProminentSubject {
                // Keep top candidates available in the Refine sheet while leaving the batch item unselected
                scan = ScanResult(
                    id: rawScan.id,
                    outcome: .unrecognized(reason: .belowConfidenceThreshold(topMarineConfidence: rawScan.rawTopCandidates.first?.confidence ?? 0.0)),
                    rawTopCandidates: rawScan.rawTopCandidates,
                    negativeAnchorProbability: rawScan.negativeAnchorProbability,
                    leadingNegativeAnchorId: rawScan.leadingNegativeAnchorId,
                    inferenceTimeMs: rawScan.inferenceTimeMs
                )
            } else {
                scan = rawScan
            }

            let primaryTaxon = scan.primaryTaxon
            let item = DiveRollItem(
                rawImageData: data,
                cgImage: cgImage,
                exifMetadata: exif,
                subjectMask: mask,
                scanResult: scan,
                selectedTaxon: primaryTaxon,
                selectedConfidence: scan.primaryConfidence,
                identificationSource: .aiMatched,
                isSelectedForLogging: primaryTaxon != nil
            )
            results.append(item)
        }

        return results
    }

    @discardableResult
    static func saveSelectedItems(
        _ items: [DiveRollItem],
        sharedDiveSiteName: String,
        sharedDepthMeters: Double,
        fallbackLatitude: Double?,
        fallbackLongitude: Double?,
        persistence: PersistenceController = .shared
    ) -> [SightingRecordMO] {
        var savedRecords: [SightingRecordMO] = []
        let now = Date()

        for item in items where item.isSelectedForLogging {
            guard let taxon = item.selectedTaxon else { continue }
            let fullData = encodeJPEGData(from: item.cgImage, quality: 0.85) ?? item.rawImageData
            let thumbData = item.subjectMask.flatMap { encodeJPEGData(from: $0.croppedCGImage, quality: 0.80) }

            let lat = item.exifMetadata.latitude ?? fallbackLatitude
            let lon = item.exifMetadata.longitude ?? fallbackLongitude
            let timestamp = item.exifMetadata.captureDate ?? now

            let record = persistence.addSighting(
                taxon: taxon,
                confidence: item.selectedConfidence,
                identificationSource: item.identificationSource,
                fullImageData: fullData,
                thumbnailImageData: thumbData,
                latitude: lat,
                longitude: lon,
                locationName: sharedDiveSiteName,
                depthMeters: sharedDepthMeters,
                notes: item.notes,
                timestamp: timestamp
            )
            savedRecords.append(record)
        }

        return savedRecords
    }

    static func decodeUprightCGImage(from data: Data) -> CGImage? {
        #if canImport(UIKit)
        if let uiImage = UIImage(data: data) {
            if uiImage.imageOrientation == .up, let cg = uiImage.cgImage {
                return cg
            }
            let size = uiImage.size
            if size.width > 0 && size.height > 0 {
                let format = UIGraphicsImageRendererFormat()
                format.scale = uiImage.scale
                let renderer = UIGraphicsImageRenderer(size: size, format: format)
                return renderer.image { _ in
                    uiImage.draw(in: CGRect(origin: .zero, size: size))
                }.cgImage
            }
        }
        #endif
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else {
            return nil
        }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }

    static func encodeJPEGData(from cgImage: CGImage, quality: Double = 0.85) -> Data? {
        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            mutableData,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            return nil
        }
        let options = [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary
        CGImageDestinationAddImage(dest, cgImage, options)
        guard CGImageDestinationFinalize(dest) else {
            return nil
        }
        return mutableData as Data
    }
}
