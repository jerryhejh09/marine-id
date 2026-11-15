import Foundation
import UIKit

final class SpeciesCatalogService: ObservableObject {
    static let shared = SpeciesCatalogService()

    @Published private(set) var allSpecies: [MarineSpecies] = []
    private var speciesById: [String: MarineSpecies] = [:]

    var categories: [String] {
        let unique = Set(allSpecies.map(\.category))
        return ["All"] + unique.sorted()
    }

    init() {
        loadCatalog()
    }

    private func loadCatalog() {
        let candidateURLs: [URL?] = [
            Bundle.main.url(forResource: "marine_species", withExtension: "json"),
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("data/marine_species.json")
        ]

        for candidate in candidateURLs.compactMap({ $0 }) {
            if let data = try? Data(contentsOf: candidate),
               let decoded = try? JSONDecoder().decode(MarineSpeciesCatalog.self, from: data) {
                self.allSpecies = decoded.species
                self.speciesById = Dictionary(uniqueKeysWithValues: decoded.species.map { ($0.id, $0) })
                return
            }
        }
    }

    func species(forId id: String) -> MarineSpecies? {
        speciesById[id]
    }

    func filterSpecies(
        query: String,
        category: String = "All",
        threatenedOnly: Bool = false,
        hazardousOnly: Bool = false
    ) -> [MarineSpecies] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        return allSpecies.filter { item in
            let matchesCategory = (category == "All") || (item.category == category)
            let matchesThreat = !threatenedOnly || item.iucnStatus.isThreatened
            let matchesHazard = !hazardousOnly || (item.hazardLevel != .harmless)

            guard matchesCategory && matchesThreat && matchesHazard else { return false }
            guard !trimmed.isEmpty else { return true }

            return item.commonName.lowercased().contains(trimmed)
                || item.chineseName.lowercased().contains(trimmed)
                || item.scientificName.lowercased().contains(trimmed)
                || item.taxonomy.family.lowercased().contains(trimmed)
                || item.habitat.lowercased().contains(trimmed)
                || item.regions.contains(where: { $0.lowercased().contains(trimmed) })
        }
    }

    /// Renders a colored specimen card image for simulator testing and fallback thumbnails
    /// whose RGB distribution matches the species' calibrated CoreML color signature.
    func renderSpecimenSampleImage(for species: MarineSpecies, size: CGSize = CGSize(width: 448, height: 448)) -> UIImage {
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { context in
            let cgContext = context.cgContext
            let c1 = UIColor(species.primaryColor)
            let c2 = UIColor(species.secondaryColor)

            // 70% primary color region, 30% secondary color region to match CoreML calibration
            cgContext.setFillColor(c1.cgColor)
            cgContext.fill(CGRect(x: 0, y: 0, width: size.width, height: size.height * 0.72))

            cgContext.setFillColor(c2.cgColor)
            cgContext.fill(CGRect(x: 0, y: size.height * 0.72, width: size.width, height: size.height * 0.28))

            // Subtle decorative wave stripes
            cgContext.setFillColor(c2.withAlphaComponent(0.25).cgColor)
            cgContext.fillEllipse(in: CGRect(x: size.width * 0.18, y: size.height * 0.18, width: size.width * 0.64, height: size.height * 0.42))

            if let symbolImage = UIImage(systemName: species.heroSymbol)?
                .withTintColor(.white.withAlphaComponent(0.85), renderingMode: .alwaysOriginal) {
                let iconRect = CGRect(
                    x: size.width * 0.30,
                    y: size.height * 0.24,
                    width: size.width * 0.40,
                    height: size.height * 0.32
                )
                symbolImage.draw(in: iconRect)
            }
        }
    }
}
