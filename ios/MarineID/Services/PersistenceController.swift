import CoreData
import Foundation
import UIKit

// MARK: - CoreData Sighting Managed Object

@objc(SightingRecordMO)
public final class SightingRecordMO: NSManagedObject, Identifiable {
    @NSManaged public var id: UUID
    @NSManaged public var speciesId: String
    @NSManaged public var commonName: String
    @NSManaged public var scientificName: String
    @NSManaged public var confidence: Double
    @NSManaged public var timestamp: Date
    @NSManaged public var hasLocation: Bool
    @NSManaged public var latitude: Double
    @NSManaged public var longitude: Double
    @NSManaged public var locationName: String?
    @NSManaged public var depthMeters: Double
    @NSManaged public var notes: String
    @NSManaged public var photoFileName: String?
}

extension SightingRecordMO {
    @nonobjc public class func fetchRequest() -> NSFetchRequest<SightingRecordMO> {
        let request = NSFetchRequest<SightingRecordMO>(entityName: "SightingRecordMO")
        request.sortDescriptors = [NSSortDescriptor(keyPath: \SightingRecordMO.timestamp, ascending: false)]
        return request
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

    init(inMemory: Bool = false) {
        let model = Self.makeManagedObjectModel()
        container = NSPersistentContainer(name: "MarineIDLogbook", managedObjectModel: model)

        if inMemory {
            let description = NSPersistentStoreDescription()
            description.url = URL(fileURLWithPath: "/dev/null")
            container.persistentStoreDescriptions = [description]
        }

        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        photosDirectoryURL = docs.appendingPathComponent("SightingPhotos", isDirectory: true)
        try? FileManager.default.createDirectory(at: photosDirectoryURL, withIntermediateDirectories: true)

        container.loadPersistentStores { _, error in
            if let error = error {
                print("[PersistenceController] CoreData store load error: \(error.localizedDescription)")
            }
        }
        container.viewContext.automaticallyMergesChangesFromParent = true
        container.viewContext.mergePolicy = NSMergeByPropertyObjectTrumpMergePolicy

        fetchSightings()

        if inMemory && sightings.isEmpty {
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

    @discardableResult
    func addSighting(
        species: MarineSpecies,
        confidence: Double,
        image: UIImage?,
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
        record.speciesId = species.id
        record.commonName = species.commonName
        record.scientificName = species.scientificName
        record.confidence = confidence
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

        if let image = image, let savedName = saveSightingPhoto(image: image, id: recordId) {
            record.photoFileName = savedName
        }

        saveContext()
        fetchSightings()
        return record
    }

    func deleteSighting(_ record: SightingRecordMO) {
        if let photoFileName = record.photoFileName {
            let fileURL = photosDirectoryURL.appendingPathComponent(photoFileName)
            try? FileManager.default.removeItem(at: fileURL)
        }
        container.viewContext.delete(record)
        saveContext()
        fetchSightings()
    }

    func loadSightingPhoto(named fileName: String?) -> UIImage? {
        guard let fileName = fileName else { return nil }
        let fileURL = photosDirectoryURL.appendingPathComponent(fileName)
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        return UIImage(data: data)
    }

    private func saveSightingPhoto(image: UIImage, id: UUID) -> String? {
        let fileName = "\(id.uuidString).jpg"
        let fileURL = photosDirectoryURL.appendingPathComponent(fileName)
        guard let data = image.jpegData(compressionQuality: 0.85) else { return nil }
        do {
            try data.write(to: fileURL, options: .atomic)
            return fileName
        } catch {
            print("[PersistenceController] Failed to write photo: \(error)")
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
        let catalog = SpeciesCatalogService.shared
        guard let clownfish = catalog.species(forId: "amphiprion_ocellaris"),
              let manta = catalog.species(forId: "mobula_alfredi") else { return }

        _ = addSighting(
            species: clownfish,
            confidence: 0.94,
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
            image: catalog.renderSpecimenSampleImage(for: manta),
            latitude: -8.7215,
            longitude: 115.4510,
            locationName: "Manta Point, Nusa Penida",
            depthMeters: 14.0,
            notes: "Cruising over the cleaning station in mild surge.",
            timestamp: Date().addingTimeInterval(-86400 * 5)
        )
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
            attribute("commonName", type: .stringAttributeType, defaultValue: ""),
            attribute("scientificName", type: .stringAttributeType, defaultValue: ""),
            attribute("confidence", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("timestamp", type: .dateAttributeType),
            attribute("hasLocation", type: .booleanAttributeType, defaultValue: false),
            attribute("latitude", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("longitude", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("locationName", type: .stringAttributeType, isOptional: true),
            attribute("depthMeters", type: .doubleAttributeType, defaultValue: 0.0),
            attribute("notes", type: .stringAttributeType, defaultValue: ""),
            attribute("photoFileName", type: .stringAttributeType, isOptional: true)
        ]

        model.entities = [entity]
        return model
    }
}
