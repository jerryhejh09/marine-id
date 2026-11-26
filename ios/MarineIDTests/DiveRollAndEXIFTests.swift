import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
#if canImport(XCTest)
import XCTest
#endif

struct DiveRollAndEXIFTests {
    static func runAll() throws {
        try testEXIFExtractionDateTimeOriginalAndSignedGPS()
        try testEXIFExtractionReturnsNilWhenTagsAbsent()
        try testDiveRollBatchScanProcessesAndSavesSharedDiveSite()
        print("✅ All DiveRollAndEXIFTests passed")
    }

    static func testEXIFExtractionDateTimeOriginalAndSignedGPS() throws {
        // South & East (Indonesia: -8.65, +119.56)
        let seJPEG = try makeFixtureJPEG(
            rgb: (255, 110, 20),
            exifDateTimeOriginal: "2025:07:14 10:32:45",
            gps: (lat: 8.65, latRef: "S", lon: 119.56, lonRef: "E", altitude: 12.0)
        )
        let metaSE = EXIFExtractor.extractMetadata(from: seJPEG)
        guard let dateSE = metaSE.captureDate else {
            throw TestError("Expected parsed EXIF captureDate")
        }
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone.current
        let comps = cal.dateComponents([.year, .month, .day, .hour, .minute, .second], from: dateSE)
        try expectEqual(comps.year, 2025, "EXIF year")
        try expectEqual(comps.month, 7, "EXIF month")
        try expectEqual(comps.day, 14, "EXIF day")
        try expectEqual(comps.hour, 10, "EXIF hour")
        try expectEqual(comps.minute, 32, "EXIF minute")
        try expectEqual(comps.second, 45, "EXIF second")

        guard let latSE = metaSE.latitude, let lonSE = metaSE.longitude else {
            throw TestError("Expected signed GPS coordinates")
        }
        try expectTrue(abs(latSE - (-8.65)) < 1e-4, "South latitude is negative (-8.65)")
        try expectTrue(abs(lonSE - 119.56) < 1e-4, "East longitude is positive (+119.56)")

        // North & West (Caribbean: +18.22, -63.05)
        let nwJPEG = try makeFixtureJPEG(
            rgb: (50, 120, 90),
            exifDateTimeOriginal: "2025:08:01 15:05:10",
            gps: (lat: 18.22, latRef: "N", lon: 63.05, lonRef: "W", altitude: nil)
        )
        let metaNW = EXIFExtractor.extractMetadata(from: nwJPEG)
        try expectTrue(abs((metaNW.latitude ?? 0) - 18.22) < 1e-4, "North latitude is positive (+18.22)")
        try expectTrue(abs((metaNW.longitude ?? 0) - (-63.05)) < 1e-4, "West longitude is negative (-63.05)")
    }

    static func testEXIFExtractionReturnsNilWhenTagsAbsent() throws {
        let plainJPEG = try makeFixtureJPEG(
            rgb: (10, 40, 80),
            exifDateTimeOriginal: nil,
            gps: nil
        )
        let meta = EXIFExtractor.extractMetadata(from: plainJPEG)
        try expectTrue(meta.captureDate == nil, "captureDate is nil when EXIF date is absent")
        try expectTrue(meta.latitude == nil, "latitude is nil when GPS tag is absent")
        try expectTrue(meta.longitude == nil, "longitude is nil when GPS tag is absent")
    }

    static func testDiveRollBatchScanProcessesAndSavesSharedDiveSite() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let scanEngine = try ScanEngine(
            catalog: catalog,
            compiledModelURL: URL(fileURLWithPath: "models/weights/MarineSpeciesClassifier.mlmodelc")
        )
        let segmentationService = SubjectSegmentationService()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("MarineIDTests_DiveRoll_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let persistence = PersistenceController(inMemory: true, seedSamples: false, photosDirectoryURL: tempDir)

        // Photo 1: Clownfish with full EXIF date & GPS
        let photo1 = try makeFixtureJPEG(
            rgb: (255, 159, 106), // amphiprion_ocellaris signature
            exifDateTimeOriginal: "2025:07:14 09:15:00",
            gps: (lat: 7.28, latRef: "N", lon: 134.22, lonRef: "E", altitude: nil)
        )
        // Photo 2: Green Sea Turtle with EXIF date only (no GPS -> should use fallback GPS)
        let photo2 = try makeFixtureJPEG(
            rgb: (115, 126, 84), // chelonia_mydas signature
            exifDateTimeOriginal: "2025:07:14 09:40:00",
            gps: nil
        )
        // Photo 3: High-vis magenta dive gear (__neg_gear -> .unrecognized -> deselected by default)
        let photo3 = try makeFixtureJPEG(
            rgb: (224, 31, 217),
            exifDateTimeOriginal: nil,
            gps: nil
        )

        let items = DiveRollScanCoordinator.processBatch(
            photoDataItems: [photo1, photo2, photo3],
            catalog: catalog,
            scanEngine: scanEngine,
            segmentationService: segmentationService
        )

        try expectEqual(items.count, 3, "Processes all 3 photos in Dive Roll Scan queue")
        try expectEqual(items[0].selectedTaxon?.id, "amphiprion_ocellaris", "Photo 1 matches Ocellaris Clownfish")
        try expectEqual(items[0].isSelectedForLogging, true, "Recognized photo 1 is selected by default")
        try expectTrue(items[0].exifMetadata.captureDate != nil, "Photo 1 retains EXIF captureDate")
        try expectTrue(abs((items[0].exifMetadata.latitude ?? 0) - 7.28) < 1e-4, "Photo 1 retains EXIF latitude")

        try expectEqual(items[1].selectedTaxon?.id, "chelonia_mydas", "Photo 2 matches Green Sea Turtle")
        try expectEqual(items[1].isSelectedForLogging, true, "Recognized photo 2 is selected by default")

        try expectEqual(items[2].scanResult.isRecognizedMarineOrganism, false, "Photo 3 resolves to .unrecognized")
        try expectEqual(items[2].isSelectedForLogging, false, "Unrecognized photo 3 is deselected by default")

        // Batch-save selected items under shared Dive Site name with fallback coordinate (7.29, 134.23)
        let saved = DiveRollScanCoordinator.saveSelectedItems(
            items,
            sharedDiveSiteName: "Blue Corner, Palau",
            sharedDepthMeters: 18.0,
            fallbackLatitude: 7.29,
            fallbackLongitude: 134.23,
            persistence: persistence
        )

        try expectEqual(saved.count, 2, "Batch saves only the 2 selected sightings")
        try expectEqual(persistence.sightings.count, 2, "Logbook now contains 2 sightings")
        try expectTrue(
            saved.allSatisfy { $0.locationName == "Blue Corner, Palau" && abs($0.depthMeters - 18.0) < 1e-6 },
            "All batch-saved sightings share the Dive Site name and depth"
        )

        // Photo 1 keeps its EXIF GPS (7.28, 134.22); Photo 2 falls back to (7.29, 134.23)
        let savedTurtle = saved.first { $0.taxonId == "chelonia_mydas" }
        try expectTrue(abs((savedTurtle?.latitude ?? 0) - 7.29) < 1e-4, "Missing EXIF GPS falls back to device GPS")
        let savedClownfish = saved.first { $0.taxonId == "amphiprion_ocellaris" }
        try expectTrue(abs((savedClownfish?.latitude ?? 0) - 7.28) < 1e-4, "Present EXIF GPS overrides device GPS")
        try expectEqual(savedClownfish?.timestamp, items[0].exifMetadata.captureDate, "Persisted Sighting preserves EXIF capture timestamp")
    }

    private static func makeFixtureJPEG(
        rgb: (UInt8, UInt8, UInt8),
        exifDateTimeOriginal: String?,
        gps: (lat: Double, latRef: String, lon: Double, lonRef: String, altitude: Double?)?
    ) throws -> Data {
        let size = 64
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        for i in stride(from: 0, to: pixels.count, by: 4) {
            pixels[i] = rgb.0
            pixels[i + 1] = rgb.1
            pixels[i + 2] = rgb.2
            pixels[i + 3] = 255
        }
        guard let ctx = CGContext(
            data: &pixels,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: size * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), let cgImage = ctx.makeImage() else {
            throw TestError("Failed to synthesize CGImage for EXIF fixture")
        }

        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw TestError("Failed to create CGImageDestination")
        }

        var metadata: [CFString: Any] = [:]
        if let exifDate = exifDateTimeOriginal {
            metadata[kCGImagePropertyExifDictionary] = [
                kCGImagePropertyExifDateTimeOriginal: exifDate
            ]
        }
        if let gps = gps {
            var gpsDict: [CFString: Any] = [
                kCGImagePropertyGPSLatitude: gps.lat,
                kCGImagePropertyGPSLatitudeRef: gps.latRef,
                kCGImagePropertyGPSLongitude: gps.lon,
                kCGImagePropertyGPSLongitudeRef: gps.lonRef
            ]
            if let alt = gps.altitude {
                gpsDict[kCGImagePropertyGPSAltitude] = alt
            }
            metadata[kCGImagePropertyGPSDictionary] = gpsDict
        }

        CGImageDestinationAddImage(dest, cgImage, metadata as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            throw TestError("Failed to finalize JPEG fixture")
        }
        return mutableData as Data
    }
}

#if canImport(XCTest)
final class DiveRollAndEXIFXCTests: XCTestCase {
    func testEXIFExtractionDateTimeOriginalAndSignedGPS() throws {
        try DiveRollAndEXIFTests.testEXIFExtractionDateTimeOriginalAndSignedGPS()
    }

    func testEXIFExtractionReturnsNilWhenTagsAbsent() throws {
        try DiveRollAndEXIFTests.testEXIFExtractionReturnsNilWhenTagsAbsent()
    }

    func testDiveRollBatchScanProcessesAndSavesSharedDiveSite() throws {
        try DiveRollAndEXIFTests.testDiveRollBatchScanProcessesAndSavesSharedDiveSite()
    }
}
#endif
