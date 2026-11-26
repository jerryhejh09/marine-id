import CoreData
import Foundation
#if canImport(UIKit)
import UIKit
#endif

// MARK: - Identification Source (GLOSSARY.md)

enum IdentificationSource: String, Codable, CaseIterable, Hashable {
    case aiMatched
    case candidateSelected
    case manualOverride

    var displayLabel: String {
        switch self {
        case .aiMatched:
            return "AI Matched"
        case .candidateSelected:
            return "Candidate Selected"
        case .manualOverride:
            return "Manual Override"
        }
    }

    var badgeIcon: String {
        switch self {
        case .aiMatched:
            return "sparkles"
        case .candidateSelected:
            return "list.number"
        case .manualOverride:
            return "hand.draw.fill"
        }
    }
}

// MARK: - Rank-Separated Logbook Summary Metrics

struct LogbookSummary: Equatable {
    let totalSightingsCount: Int
    let uniqueSpeciesCount: Int
    let higherRankSightingsCount: Int
    let threatenedSightingsCount: Int
}

// MARK: - CoreData Sighting Managed Object

@objc(SightingRecordMO)
public final class SightingRecordMO: NSManagedObject, Identifiable {
    @NSManaged public var id: UUID
    @NSManaged public var speciesId: String
    @NSManaged public var taxonRankRaw: String
    @NSManaged public var commonName: String
    @NSManaged public var scientificName: String
    @NSManaged public var confidence: Double
    @NSManaged public var identificationSourceRaw: String
    @NSManaged public var timestamp: Date
    @NSManaged public var hasLocation: Bool
    @NSManaged public var latitude: Double
    @NSManaged public var longitude: Double
    @NSManaged public var locationName: String?
    @NSManaged public var depthMeters: Double
    @NSManaged public var notes: String
    @NSManaged public var photoFileName: String?
    @NSManaged public var thumbnailFileName: String?
}

typealias Sighting = SightingRecordMO

extension SightingRecordMO {
    @nonobjc public class func fetchRequest() -> NSFetchRequest<SightingRecordMO> {
        let request = NSFetchRequest<SightingRecordMO>(entityName: "SightingRecordMO")
        request.sortDescriptors = [NSSortDescriptor(keyPath: \SightingRecordMO.timestamp, ascending: false)]
        return request
    }

    var taxonId: String {
        speciesId
    }

    var taxonRank: TaxonRank {
        TaxonRank(rawValue: taxonRankRaw) ?? .species
    }

    var identificationSource: IdentificationSource {
        IdentificationSource(rawValue: identificationSourceRaw) ?? .aiMatched
    }

    var fullPhotoFileName: String? {
        photoFileName
    }

    var formattedCoordinates: String? {
        guard hasLocation else { return nil }
        let latDir = latitude >= 0 ? "N" : "S"
        let lonDir = longitude >= 0 ? "E" : "W"
        return String(format: "%.4f° %@, %.4f° %@", abs(latitude), latDir, abs(longitude), lonDir)
    }
}

// MARK: - CoreData Persistence Controller

final class PersistenceController: ObservableObject {
    static let shared = PersistenceController()
    static let preview = PersistenceController(inMemory: true)

    let container: NSPersistentContainer
    @Published private(set) var sightings: [SightingRecordMO] = []

    private let photosDirectoryURL: URL

    private static let sharedManagedObjectModel: NSManagedObjectModel = makeManagedObjectModel()

    init(
        inMemory: Bool = false,
        seedSamples: Bool = true,
        photosDirectoryURL: URL? = nil
    ) {
        container = NSPersistentContainer(name: "MarineIDLogbook", managedObjectModel: Self.sharedManagedObjectModel)

        if inMemory {
            let description = NSPersistentStoreDescription()
            description.url = URL(fileURLWithPath: "/dev/null")
            container.persistentStoreDescriptions = [description]
        }

        if let customDir = photosDirectoryURL {
            self.photosDirectoryURL = customDir
        } else {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
            self.photosDirectoryURL = docs.appendingPathComponent("SightingPhotos", isDirectory: true)
        }
        try? FileManager.default.createDirectory(at: self.photosDirectoryURL, withIntermediateDirectories: true)

        container.loadPersistentStores { _, error in
            if let error = error {
                print("[PersistenceController] CoreData store load error: \(error.localizedDescription)")
            }
        }
        container.viewContext.automaticallyMergesChangesFromParent = true
        container.viewContext.mergePolicy = NSMergeByPropertyObjectTrumpMergePolicy

        fetchSightings()

        if inMemory && seedSamples && sightings.isEmpty {
            seedSampleSightings()
        }
    }

    func fetchSightings() {
        let request = SightingRecordMO.fetchRequest()
        do {
            sightings = try container.viewContext.fetch(request)
        } catch {
            print("[PersistenceController] Failed to fetch sightings: \(error)")
            sightings = []
        }
    }

    func logbookSummary(catalog: SpeciesCatalogService = .shared) -> LogbookSummary {
        let speciesRecords = sightings.filter { $0.taxonRank == .species }
        let uniqueSpeciesCount = Set(speciesRecords.map(\.taxonId)).count
        let higherRankCount = sightings.filter { $0.taxonRank == .genus || $0.taxonRank == .family }.count
        let threatenedCount = sightings.filter { record in
            catalog.taxon(forId: record.taxonId)?.iucnStatus.isThreatened == true
        }.count

        return LogbookSummary(
            totalSightingsCount: sightings.count,
            uniqueSpeciesCount: uniqueSpeciesCount,
            higherRankSightingsCount: higherRankCount,
            threatenedSightingsCount: threatenedCount
        )
    }

    @discardableResult
    func addSighting(
        taxon: Taxon,
        confidence: Double,
        identificationSource: IdentificationSource = .aiMatched,
        fullImageData: Data?,
        thumbnailImageData: Data?,
        latitude: Double?,
        longitude: Double?,
        locationName: String,
        depthMeters: Double,
        notes: String,
        timestamp: Date = Date()
    ) -> SightingRecordMO {
        let context = container.viewContext
        let record = SightingRecordMO(context: context)
        let recordId = UUID()
        record.id = recordId
        record.speciesId = taxon.id
        record.taxonRankRaw = taxon.rank.rawValue
        record.commonName = taxon.commonName
        record.scientificName = taxon.scientificName
        record.confidence = confidence
        record.identificationSourceRaw = identificationSource.rawValue
        record.timestamp = timestamp
        if let lat = latitude, let lon = longitude {
            record.hasLocation = true
            record.latitude = lat
            record.longitude = lon
        } else {
            record.hasLocation = false
            record.latitude = 0
            record.longitude = 0
        }
        let trimmedLoc = locationName.trimmingCharacters(in: .whitespacesAndNewlines)
        record.locationName = trimmedLoc.isEmpty ? nil : trimmedLoc
        record.depthMeters = depthMeters
        record.notes = notes.trimmingCharacters(in: .whitespacesAndNewlines)

        if let fullData = fullImageData,
           let savedFullName = savePhotoData(fullData, fileName: "\(recordId.uuidString).jpg") {
            record.photoFileName = savedFullName
        }

        if let thumbData = thumbnailImageData,
           let savedThumbName = savePhotoData(thumbData, fileName: "\(recordId.uuidString)_thumb.jpg") {
            record.thumbnailFileName = savedThumbName
        }

        saveContext()
        fetchSightings()
        return record
    }

    #if canImport(UIKit)
    @discardableResult
    func addSighting(
        species: MarineSpecies,
        confidence: Double,
        identificationSource: IdentificationSource = .aiMatched,
        image: UIImage?,
        thumbnailImage: UIImage? = nil,
        latitude: Double?,
        longitude: Double?,
        locationName: String,
        depthMeters: Double,
        notes: String,
        timestamp: Date = Date()
    ) -> SightingRecordMO {
        let fullData = image?.jpegData(compressionQuality: 0.85)
        let thumbData = thumbnailImage?.jpegData(compressionQuality: 0.80)
        return addSighting(
            taxon: species,
            confidence: confidence,
            identificationSource: identificationSource,
            fullImageData: fullData,
            thumbnailImageData: thumbData,
            latitude: latitude,
            longitude: longitude,
            locationName: locationName,
            depthMeters: depthMeters,
            notes: notes,
            timestamp: timestamp
        )
    }

    func loadSightingPhoto(named fileName: String?) -> UIImage? {
        guard let data = loadPhotoData(named: fileName) else { return nil }
        return UIImage(data: data)
    }
    #endif

    func deleteSighting(_ record: SightingRecordMO) {
        if let photoFileName = record.photoFileName {
            let fileURL = photosDirectoryURL.appendingPathComponent(photoFileName)
            try? FileManager.default.removeItem(at: fileURL)
        }
        if let thumbnailFileName = record.thumbnailFileName {
            let thumbURL = photosDirectoryURL.appendingPathComponent(thumbnailFileName)
            try? FileManager.default.removeItem(at: thumbURL)
        }
        container.viewContext.delete(record)
        saveContext()
        fetchSightings()
    }

    func loadPhotoData(named fileName: String?) -> Data? {
        guard let fileName = fileName else { return nil }
        let fileURL = photosDirectoryURL.appendingPathComponent(fileName)
        return try? Data(contentsOf: fileURL)
    }

    private func savePhotoData(_ data: Data, fileName: String) -> String? {
        let fileURL = photosDirectoryURL.appendingPathComponent(fileName)
        do {
            try data.write(to: fileURL, options: .atomic)
            return fileName
        } catch {
            print("[PersistenceController] Failed to write photo \(fileName): \(error)")
            return nil
        }
    }

    private func saveContext() {
        let context = container.viewContext
        guard context.hasChanges else { return }
        do {
            try context.save()
        } catch {
            print("[PersistenceController] CoreData save error: \(error)")
        }
    }

    private func seedSampleSightings() {
        #if canImport(UIKit)
        let catalog = SpeciesCatalogService.shared
        guard let clownfish = catalog.species(forId: "amphiprion_ocellaris"),
              let manta = catalog.species(forId: "mobula_alfredi") else { return }

        _ = addSighting(
            species: clownfish,
            confidence: 0.94,
            identificationSource: .aiMatched,
            image: catalog.renderSpecimenSampleImage(for: clownfish),
            latitude: 8.6500,
            longitude: 119.5600,
            locationName: "Batu Bolong Reef, Komodo",
            depthMeters: 9.5,
            notes: "Pair guarding eggs at the base of a magnificent sea anemone.",
            timestamp: Date().addingTimeInterval(-86400 * 2)
        )

        _ = addSighting(
            species: manta,
            confidence: 0.91,
            identificationSource: .aiMatched,
            image: catalog.renderSpecimenSampleImage(for: manta),
            latitude: -8.7215,
            longitude: 115.4510,
            locationName: "Manta Point, Nusa Penida",
            depthMeters: 14.0,
            notes: "Cruising over the cleaning station in mild surge.",
            timestamp: Date().addingTimeInterval(-86400 * 5)
        )
        #endif
    }

    // MARK: - Programmatic CoreData Schema (iOS 16+ Compatible)

    private static func makeManagedObjectModel() -> NSManagedObjectModel {
        let model = NSManagedObjectModel()

        let entity = NSEntityDescription()
        entity.name = "SightingRecordMO"
        entity.managedObjectClassName = NSStringFromClass(SightingRecordMO.self)

        func attribute(
            _ name: String,
            type: NSAttributeType,
            isOptional: Bool = false,
            defaultValue: Any? = nil
        ) -> NSAttributeDescription {
            let attr = NSAttributeDescription()
            attr.name = name
            attr.attributeType = type
            attr.isOptional = isOptional
            attr.defaultValue = defaultValue
            return attr
        }

        entity.properties = [
            attribute("id", type: .UUIDAttributeType),
            attribute("speciesId", type: .stringAttributeType, defaultValue: ""),
            attribute("taxonRankRaw", type: .stringAttributeType, defaultValue: TaxonRank.species.rawValue),
            attribute("commonName", type: .stringAttributeType, defaultValue: ""),
            attribute("scientificName", type: .stringAttributeType, defaultValue: ""),
            attribute("confidence", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("identificationSourceRaw", type: .stringAttributeType, defaultValue: IdentificationSource.aiMatched.rawValue),
            attribute("timestamp", type: .dateAttributeType),
            attribute("hasLocation", type: .booleanAttributeType, defaultValue: false),
            attribute("latitude", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("longitude", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("locationName", type: .stringAttributeType, isOptional: true),
            attribute("depthMeters", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("notes", type: .stringAttributeType, defaultValue: ""),
            attribute("photoFileName", type: .stringAttributeType, isOptional: true),
            attribute("thumbnailFileName", type: .stringAttributeType, isOptional: true)
        ]

        model.entities = [entity]
        return model
    }
}
