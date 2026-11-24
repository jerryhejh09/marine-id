import Foundation
#if canImport(UIKit)
import UIKit
#endif

final class SpeciesCatalogService: ObservableObject {
    static let shared = SpeciesCatalogService()

    @Published private(set) var allSpecies: [Taxon] = []
    @Published private(set) var allTaxa: [Taxon] = []

    private var taxaById: [String: Taxon] = [:]
    private var taxaByRank: [TaxonRank: [Taxon]] = [:]
    private var childrenByParentId: [String: [Taxon]] = [:]

    var categories: [String] {
        let unique = Set(allSpecies.map(\.category))
        return ["All"] + unique.sorted()
    }

    init(catalogURL: URL? = nil) {
        loadCatalog(customURL: catalogURL)
    }

    private func loadCatalog(customURL: URL?) {
        var candidateURLs: [URL] = []
        if let customURL = customURL {
            candidateURLs.append(customURL)
        }
        if let bundleURL = Bundle.main.url(forResource: "marine_species", withExtension: "json") {
            candidateURLs.append(bundleURL)
        }
        candidateURLs.append(
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("data/marine_species.json")
        )

        for candidate in candidateURLs {
            if let data = try? Data(contentsOf: candidate),
               let decoded = try? JSONDecoder().decode(MarineSpeciesCatalog.self, from: data) {
                buildTaxonHierarchy(from: decoded)
                return
            }
        }
    }

    private func buildTaxonHierarchy(from catalog: MarineSpeciesCatalog) {
        let familyProfilesById: [String: FamilyProfile] = Dictionary(
            uniqueKeysWithValues: (catalog.families ?? []).map { ($0.id, $0) }
        )

        // Group species by family and genus to aggregate neutral metadata (regions, max size)
        let speciesByFamilyId = Dictionary(grouping: catalog.species, by: { $0.taxonomy.familyTaxonId })
        let speciesByGenusId = Dictionary(grouping: catalog.species, by: { $0.taxonomy.genusTaxonId })

        var map: [String: Taxon] = [:]
        var synthesizedFamilies: [String: Taxon] = [:]
        var synthesizedGenera: [String: Taxon] = [:]

        for (famKey, members) in speciesByFamilyId {
            guard let representative = members.first else { continue }
            let profile = familyProfilesById[famKey]
            let aggregatedRegions = Array(Set(members.flatMap(\.regions))).sorted()
            let maxMemberSize = members.map(\.maxSizeCm).max() ?? representative.maxSizeCm

            let famTaxon = Taxon(
                id: famKey,
                inatTaxonId: 0,
                rank: .family,
                tier: .tier1,
                parentId: nil,
                commonName: profile?.commonName ?? "\(representative.taxonomy.family) Family",
                chineseName: profile?.chineseName ?? "\(representative.taxonomy.family)科",
                scientificName: representative.taxonomy.family,
                category: representative.category,
                taxonomy: Taxonomy(
                    kingdom: representative.taxonomy.kingdom,
                    phylum: representative.taxonomy.phylum,
                    className: representative.taxonomy.className,
                    order: representative.taxonomy.order,
                    family: representative.taxonomy.family,
                    genus: "-",
                    species: "-"
                ),
                iucnStatus: .dd,
                depthRangeMeters: representative.depthRangeMeters,
                maxSizeCm: maxMemberSize,
                habitat: profile?.habitat ?? representative.habitat,
                description: profile?.description ?? representative.description,
                identificationMarkers: [],
                hazardLevel: .harmless,
                hazardWarning: nil,
                regions: aggregatedRegions,
                colorPalette: representative.colorPalette,
                heroSymbol: representative.heroSymbol
            )
            synthesizedFamilies[famKey] = famTaxon
            map[famKey] = famTaxon
        }

        for (genKey, members) in speciesByGenusId {
            guard let representative = members.first else { continue }
            let famKey = representative.taxonomy.familyTaxonId
            let famTaxon = synthesizedFamilies[famKey]
            let aggregatedRegions = Array(Set(members.flatMap(\.regions))).sorted()
            let maxMemberSize = members.map(\.maxSizeCm).max() ?? representative.maxSizeCm

            let genTaxon = Taxon(
                id: genKey,
                inatTaxonId: 0,
                rank: .genus,
                tier: .tier1,
                parentId: famKey,
                commonName: "Genus \(representative.taxonomy.genus)",
                chineseName: "\(representative.taxonomy.genus)属",
                scientificName: representative.taxonomy.genus,
                category: representative.category,
                taxonomy: Taxonomy(
                    kingdom: representative.taxonomy.kingdom,
                    phylum: representative.taxonomy.phylum,
                    className: representative.taxonomy.className,
                    order: representative.taxonomy.order,
                    family: representative.taxonomy.family,
                    genus: representative.taxonomy.genus,
                    species: "-"
                ),
                iucnStatus: .dd,
                depthRangeMeters: representative.depthRangeMeters,
                maxSizeCm: maxMemberSize,
                habitat: famTaxon?.habitat ?? representative.habitat,
                description: famTaxon?.description ?? representative.description,
                identificationMarkers: [],
                hazardLevel: .harmless,
                hazardWarning: nil,
                regions: aggregatedRegions,
                colorPalette: representative.colorPalette,
                heroSymbol: representative.heroSymbol
            )
            synthesizedGenera[genKey] = genTaxon
            map[genKey] = genTaxon
        }

        var resolvedSpecies: [Taxon] = []
        for sp in catalog.species {
            let famTaxon = synthesizedFamilies[sp.taxonomy.familyTaxonId]
            let hydrated = sp.withInheritedProfile(
                description: famTaxon?.description ?? "",
                habitat: famTaxon?.habitat ?? ""
            )
            resolvedSpecies.append(hydrated)
            map[hydrated.id] = hydrated
        }

        let sortedTaxa = Array(map.values).sorted { $0.commonName < $1.commonName }
        self.allSpecies = resolvedSpecies
        self.allTaxa = sortedTaxa
        self.taxaById = map
        self.taxaByRank = Dictionary(grouping: sortedTaxa, by: \.rank)
        self.childrenByParentId = Dictionary(
            grouping: sortedTaxa.filter { $0.parentId != nil },
            by: { $0.parentId! }
        )
    }

    func taxon(forId id: String) -> Taxon? {
        taxaById[id]
    }

    func species(forId id: String) -> Taxon? {
        taxaById[id]
    }

    func taxa(ofRank rank: TaxonRank) -> [Taxon] {
        taxaByRank[rank] ?? []
    }

    /// Direct child Taxa indexed by `parentId` (Genera under a Family, or Species under a Genus).
    func childTaxa(underTaxonId parentTaxonId: String) -> [Taxon] {
        childrenByParentId[parentTaxonId] ?? []
    }

    /// All member Species under a Family or Genus (using indexed parent -> child traversal).
    func memberSpecies(underTaxonId parentTaxonId: String) -> [Taxon] {
        guard let parent = taxaById[parentTaxonId] else { return [] }
        switch parent.rank {
        case .species:
            return []
        case .genus:
            return childrenByParentId[parent.id] ?? []
        case .family:
            let childGenera = childrenByParentId[parent.id] ?? []
            return childGenera.flatMap { childrenByParentId[$0.id] ?? [] }
        }
    }

    func filterSpecies(
        query: String,
        category: String = "All",
        threatenedOnly: Bool = false,
        hazardousOnly: Bool = false
    ) -> [Taxon] {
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

    #if canImport(UIKit)
    func renderSpecimenSampleImage(for species: Taxon, size: CGSize = CGSize(width: 448, height: 448)) -> UIImage {
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { context in
            let cgContext = context.cgContext
            let c1 = UIColor(species.primaryColor)
            let c2 = UIColor(species.secondaryColor)

            cgContext.setFillColor(c1.cgColor)
            cgContext.fill(CGRect(x: 0, y: 0, width: size.width, height: size.height * 0.72))

            cgContext.setFillColor(c2.cgColor)
            cgContext.fill(CGRect(x: 0, y: size.height * 0.72, width: size.width, height: size.height * 0.28))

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

    func renderNegativeAnchorSampleImage(for anchor: NegativeBackgroundAnchor, size: CGSize = CGSize(width: 448, height: 448)) -> UIImage {
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { context in
            let cgContext = context.cgContext
            let bgColor: UIColor
            let symbolName: String
            switch anchor {
            case .diver:
                bgColor = UIColor(red: 0.08, green: 0.08, blue: 0.10, alpha: 1.0)
                symbolName = "figure.pool.swim"
            case .gear:
                bgColor = UIColor(red: 0.48, green: 0.14, blue: 0.46, alpha: 1.0)
                symbolName = "wrench.and.screwdriver.fill"
            case .emptyWater:
                bgColor = UIColor(red: 0.02, green: 0.36, blue: 0.18, alpha: 1.0)
                symbolName = "water.waves"
            case .landObject:
                bgColor = UIColor(red: 0.38, green: 0.46, blue: 0.12, alpha: 1.0)
                symbolName = "tree.fill"
            }

            cgContext.setFillColor(bgColor.cgColor)
            cgContext.fill(CGRect(origin: .zero, size: size))

            if let symbolImage = UIImage(systemName: symbolName)?
                .withTintColor(.white.withAlphaComponent(0.65), renderingMode: .alwaysOriginal) {
                let iconRect = CGRect(
                    x: size.width * 0.30,
                    y: size.height * 0.30,
                    width: size.width * 0.40,
                    height: size.height * 0.40
                )
                symbolImage.draw(in: iconRect)
            }
        }
    }

    func renderMultiSpeciesReefSampleImage(size: CGSize = CGSize(width: 448, height: 448)) -> UIImage {
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { context in
            let cgContext = context.cgContext
            // Deep reef water background
            cgContext.setFillColor(UIColor(red: 0.02, green: 0.11, blue: 0.20, alpha: 1.0).cgColor)
            cgContext.fill(CGRect(origin: .zero, size: size))

            // Top-left organism: Ocellaris Clownfish signature (1.0, 0.6227, 0.4163)
            let rectA = CGRect(x: size.width * 0.10, y: size.height * 0.10, width: size.width * 0.28, height: size.height * 0.28)
            cgContext.setFillColor(UIColor(red: 1.0, green: 0.6227, blue: 0.4163, alpha: 1.0).cgColor)
            cgContext.fill(rectA)

            // Bottom-right organism: Green Sea Turtle signature (0.4514, 0.4931, 0.3278)
            let rectB = CGRect(x: size.width * 0.62, y: size.height * 0.62, width: size.width * 0.28, height: size.height * 0.28)
            cgContext.setFillColor(UIColor(red: 0.4514, green: 0.4931, blue: 0.3278, alpha: 1.0).cgColor)
            cgContext.fill(rectB)
        }
    }
    #endif
}
