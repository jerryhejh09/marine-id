import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
#if canImport(XCTest)
import XCTest
#endif

struct LogbookSightingTests {
    static func runAll() throws {
        try testHierarchicalSightingSchemaAndIdentificationSources()
        try testRankSeparatedLogbookMetrics()
        try testFullPhotoAndThumbnailPersistenceAndDeletion()
        print("✅ All LogbookSightingTests passed")
    }

    static func testHierarchicalSightingSchemaAndIdentificationSources() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("MarineIDTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let persistence = PersistenceController(inMemory: true, seedSamples: false, photosDirectoryURL: tempDir)

        guard let clownfish = catalog.taxon(forId: "amphiprion_ocellaris"),
              let genusAmphiprion = catalog.taxon(forId: "genus_amphiprion"),
              let familyPomacentridae = catalog.taxon(forId: "family_pomacentridae") else {
            throw TestError("Expected required Taxa in catalog")
        }

        // 1. Species-rank sighting with aiMatched
        let s1 = persistence.addSighting(
            taxon: clownfish,
            confidence: 0.88,
            identificationSource: .aiMatched,
            fullImageData: nil,
            thumbnailImageData: nil,
            latitude: 8.65,
            longitude: 119.56,
            locationName: "Batu Bolong",
            depthMeters: 12.0,
            notes: "Anemone pair"
        )
        try expectEqual(s1.taxonId, "amphiprion_ocellaris", "Stores taxonId")
        try expectEqual(s1.taxonRank, .species, "Stores .species taxonRank")
        try expectEqual(s1.identificationSource, .aiMatched, "Stores .aiMatched IdentificationSource")

        // 2. Genus-rank sighting from HigherRankFallback with candidateSelected
        let s2 = persistence.addSighting(
            taxon: genusAmphiprion,
            confidence: 0.56,
            identificationSource: .candidateSelected,
            fullImageData: nil,
            thumbnailImageData: nil,
            latitude: nil,
            longitude: nil,
            locationName: "Coral Garden",
            depthMeters: 8.5,
            notes: "Murky water anemonefish"
        )
        try expectEqual(s2.taxonId, "genus_amphiprion", "Stores genus taxonId")
        try expectEqual(s2.taxonRank, .genus, "Stores .genus taxonRank")
        try expectEqual(s2.identificationSource, .candidateSelected, "Stores .candidateSelected IdentificationSource")

        // 3. Family-rank sighting with manualOverride
        let s3 = persistence.addSighting(
            taxon: familyPomacentridae,
            confidence: 1.0,
            identificationSource: .manualOverride,
            fullImageData: nil,
            thumbnailImageData: nil,
            latitude: nil,
            longitude: nil,
            locationName: "House Reef",
            depthMeters: 6.0,
            notes: "Damselfish school"
        )
        try expectEqual(s3.taxonId, "family_pomacentridae", "Stores family taxonId")
        try expectEqual(s3.taxonRank, .family, "Stores .family taxonRank")
        try expectEqual(s3.identificationSource, .manualOverride, "Stores .manualOverride IdentificationSource")
    }

    static func testRankSeparatedLogbookMetrics() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("MarineIDTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let persistence = PersistenceController(inMemory: true, seedSamples: false, photosDirectoryURL: tempDir)

        guard let clownfish = catalog.taxon(forId: "amphiprion_ocellaris"), // LC
              let turtle = catalog.taxon(forId: "chelonia_mydas"),           // EN (threatened)
              let genusSphyrna = catalog.taxon(forId: "genus_sphyrna"),
              let familyCarcharhinidae = catalog.taxon(forId: "family_carcharhinidae") else {
            throw TestError("Expected required Taxa in catalog")
        }

        // Log clownfish twice, turtle once, plus 1 genus sighting and 1 family sighting
        _ = persistence.addSighting(taxon: clownfish, confidence: 0.90, identificationSource: .aiMatched, fullImageData: nil, thumbnailImageData: nil, latitude: nil, longitude: nil, locationName: "Site A", depthMeters: 10, notes: "")
        _ = persistence.addSighting(taxon: clownfish, confidence: 0.85, identificationSource: .candidateSelected, fullImageData: nil, thumbnailImageData: nil, latitude: nil, longitude: nil, locationName: "Site B", depthMeters: 12, notes: "")
        _ = persistence.addSighting(taxon: turtle, confidence: 0.92, identificationSource: .aiMatched, fullImageData: nil, thumbnailImageData: nil, latitude: nil, longitude: nil, locationName: "Site C", depthMeters: 15, notes: "")
        _ = persistence.addSighting(taxon: genusSphyrna, confidence: 0.54, identificationSource: .aiMatched, fullImageData: nil, thumbnailImageData: nil, latitude: nil, longitude: nil, locationName: "Site D", depthMeters: 25, notes: "")
        _ = persistence.addSighting(taxon: familyCarcharhinidae, confidence: 0.58, identificationSource: .manualOverride, fullImageData: nil, thumbnailImageData: nil, latitude: nil, longitude: nil, locationName: "Site E", depthMeters: 20, notes: "")

        let summary = persistence.logbookSummary(catalog: catalog)
        try expectEqual(summary.totalSightingsCount, 5, "Total sightings is 5")
        try expectEqual(summary.uniqueSpeciesCount, 2, "Unique Species counts distinct species-rank taxa only (clownfish + turtle = 2)")
        try expectEqual(summary.higherRankSightingsCount, 2, "Higher-Rank Sightings counts genus + family records (2)")
        try expectEqual(summary.threatenedSightingsCount, 1, "Threatened Sightings counts VU/EN/CR taxa (1)")
    }

    static func testFullPhotoAndThumbnailPersistenceAndDeletion() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("MarineIDTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let persistence = PersistenceController(inMemory: true, seedSamples: false, photosDirectoryURL: tempDir)
        guard let clownfish = catalog.taxon(forId: "amphiprion_ocellaris") else {
            throw TestError("Expected clownfish Taxon")
        }

        let fullData = try makeJPEGData(width: 120, height: 90, r: 10, g: 40, b: 80)
        let thumbData = try makeJPEGData(width: 64, height: 64, r: 255, g: 110, b: 20)

        let record = persistence.addSighting(
            taxon: clownfish,
            confidence: 0.91,
            identificationSource: .aiMatched,
            fullImageData: fullData,
            thumbnailImageData: thumbData,
            latitude: nil,
            longitude: nil,
            locationName: "Anemone Wall",
            depthMeters: 7.0,
            notes: ""
        )

        guard let fullFile = record.fullPhotoFileName,
              let thumbFile = record.thumbnailFileName else {
            throw TestError("Expected both fullPhotoFileName and thumbnailFileName to be saved")
        }
        try expectTrue(fullFile != thumbFile, "Full photo and thumbnail use distinct filenames")
        try expectTrue(persistence.loadPhotoData(named: fullFile) != nil, "Full photo is readable from disk")
        try expectTrue(persistence.loadPhotoData(named: thumbFile) != nil, "Thumbnail photo is readable from disk")

        // Deleting sighting cleans up both files
        persistence.deleteSighting(record)
        try expectTrue(persistence.loadPhotoData(named: fullFile) == nil, "Full photo deleted with sighting")
        try expectTrue(persistence.loadPhotoData(named: thumbFile) == nil, "Thumbnail deleted with sighting")
    }

    private static func makeJPEGData(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8) throws -> Data {
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for i in stride(from: 0, to: pixels.count, by: 4) {
            pixels[i] = r
            pixels[i + 1] = g
            pixels[i + 2] = b
            pixels[i + 3] = 255
        }
        guard let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), let cgImage = ctx.makeImage() else {
            throw TestError("Failed to create CGImage")
        }
        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw TestError("Failed to create JPEG destination")
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw TestError("Failed to finalize JPEG data")
        }
        return mutableData as Data
    }
}

#if canImport(XCTest)
final class LogbookSightingXCTests: XCTestCase {
    func testHierarchicalSightingSchemaAndIdentificationSources() throws {
        try LogbookSightingTests.testHierarchicalSightingSchemaAndIdentificationSources()
    }

    func testRankSeparatedLogbookMetrics() throws {
        try LogbookSightingTests.testRankSeparatedLogbookMetrics()
    }

    func testFullPhotoAndThumbnailPersistenceAndDeletion() throws {
        try LogbookSightingTests.testFullPhotoAndThumbnailPersistenceAndDeletion()
    }
}
#endif
