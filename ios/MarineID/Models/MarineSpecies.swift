import Foundation
import SwiftUI

// MARK: - Taxonomic Rank & Catalog Tier

enum TaxonRank: String, Codable, CaseIterable, Hashable {
    case family
    case genus
    case species

    var displayName: String {
        switch self {
        case .family: return "Family"
        case .genus: return "Genus"
        case .species: return "Species"
        }
    }
}

enum CatalogTier: String, Codable, CaseIterable, Hashable {
    case tier1
    case tier2
}

// MARK: - Taxonomic Hierarchy

struct Taxonomy: Codable, Hashable {
    let kingdom: String
    let phylum: String
    let className: String
    let order: String
    let family: String
    let genus: String
    let species: String

    var familyTaxonId: String {
        Taxon.canonicalId(rank: .family, scientificName: family)
    }

    var genusTaxonId: String {
        Taxon.canonicalId(rank: .genus, scientificName: genus)
    }

    func defaultParentId(for rank: TaxonRank) -> String? {
        switch rank {
        case .species:
            return genusTaxonId
        case .genus:
            return familyTaxonId
        case .family:
            return nil
        }
    }

    var ranks: [(label: String, value: String, targetTaxonId: String?)] {
        [
            ("Kingdom", kingdom, nil),
            ("Phylum", phylum, nil),
            ("Class", className, nil),
            ("Order", order, nil),
            ("Family", family, family == "-" ? nil : familyTaxonId),
            ("Genus", genus, genus == "-" ? nil : genusTaxonId),
            ("Species", species, nil)
        ]
    }
}

// MARK: - IUCN Red List Conservation Status

enum IUCNStatus: String, Codable, CaseIterable, Identifiable {
    case lc = "LC"
    case nt = "NT"
    case vu = "VU"
    case en = "EN"
    case cr = "CR"
    case dd = "DD"

    var id: String { rawValue }

    var fullName: String {
        switch self {
        case .lc: return "Least Concern"
        case .nt: return "Near Threatened"
        case .vu: return "Vulnerable"
        case .en: return "Endangered"
        case .cr: return "Critically Endangered"
        case .dd: return "Data Deficient"
        }
    }

    var badgeColor: Color {
        switch self {
        case .lc: return Color(red: 0.16, green: 0.68, blue: 0.44)
        case .nt: return Color(red: 0.55, green: 0.76, blue: 0.29)
        case .vu: return Color(red: 0.95, green: 0.68, blue: 0.12)
        case .en: return Color(red: 0.93, green: 0.42, blue: 0.15)
        case .cr: return Color(red: 0.85, green: 0.18, blue: 0.22)
        case .dd: return Color.gray
        }
    }

    var isThreatened: Bool {
        switch self {
        case .vu, .en, .cr:
            return true
        case .lc, .nt, .dd:
            return false
        }
    }
}

// MARK: - Marine Biological Hazard Level

enum HazardLevel: String, Codable, CaseIterable {
    case harmless = "Harmless"
    case caution = "Caution"
    case venomous = "Venomous"
    case deadly = "Deadly"

    var iconName: String {
        switch self {
        case .harmless: return "checkmark.shield.fill"
        case .caution: return "exclamationmark.circle.fill"
        case .venomous: return "exclamationmark.triangle.fill"
        case .deadly: return "xmark.octagon.fill"
        }
    }

    var color: Color {
        switch self {
        case .harmless: return .mint
        case .caution: return .yellow
        case .venomous: return .orange
        case .deadly: return .red
        }
    }
}

// MARK: - Unified Taxon Domain Model

struct Taxon: Codable, Identifiable, Hashable {
    let id: String
    let inatTaxonId: Int
    let rank: TaxonRank
    let tier: CatalogTier
    let parentId: String?
    let commonName: String
    let chineseName: String
    let scientificName: String
    let category: String
    let taxonomy: Taxonomy
    let iucnStatus: IUCNStatus
    let depthRangeMeters: String
    let maxSizeCm: Double
    var habitat: String
    var description: String
    let identificationMarkers: [String]
    let hazardLevel: HazardLevel
    let hazardWarning: String?
    var regions: [String]
    let colorPalette: [String]
    let heroSymbol: String

    static func canonicalId(rank: TaxonRank, scientificName: String) -> String {
        "\(rank.rawValue)_\(scientificName.lowercased())"
    }

    init(
        id: String,
        inatTaxonId: Int,
        rank: TaxonRank = .species,
        tier: CatalogTier = .tier1,
        parentId: String? = nil,
        commonName: String,
        chineseName: String,
        scientificName: String,
        category: String,
        taxonomy: Taxonomy,
        iucnStatus: IUCNStatus,
        depthRangeMeters: String,
        maxSizeCm: Double,
        habitat: String,
        description: String,
        identificationMarkers: [String],
        hazardLevel: HazardLevel,
        hazardWarning: String?,
        regions: [String],
        colorPalette: [String],
        heroSymbol: String
    ) {
        self.id = id
        self.inatTaxonId = inatTaxonId
        self.rank = rank
        self.tier = tier
        self.parentId = parentId ?? taxonomy.defaultParentId(for: rank)
        self.commonName = commonName
        self.chineseName = chineseName
        self.scientificName = scientificName
        self.category = category
        self.taxonomy = taxonomy
        self.iucnStatus = iucnStatus
        self.depthRangeMeters = depthRangeMeters
        self.maxSizeCm = maxSizeCm
        self.habitat = habitat
        self.description = description
        self.identificationMarkers = identificationMarkers
        self.hazardLevel = hazardLevel
        self.hazardWarning = hazardWarning
        self.regions = regions
        self.colorPalette = colorPalette
        self.heroSymbol = heroSymbol
    }

    enum CodingKeys: String, CodingKey {
        case id, inatTaxonId, rank, tier, parentId, commonName, chineseName, scientificName
        case category, taxonomy, iucnStatus, depthRangeMeters, maxSizeCm, habitat, description
        case identificationMarkers, hazardLevel, hazardWarning, regions, colorPalette, heroSymbol
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedTaxonomy = try container.decode(Taxonomy.self, forKey: .taxonomy)
        let decodedRank = try container.decodeIfPresent(TaxonRank.self, forKey: .rank) ?? .species
        let decodedTier = try container.decodeIfPresent(CatalogTier.self, forKey: .tier) ?? .tier1

        self.id = try container.decode(String.self, forKey: .id)
        self.inatTaxonId = try container.decodeIfPresent(Int.self, forKey: .inatTaxonId) ?? 0
        self.rank = decodedRank
        self.tier = decodedTier
        self.parentId = try container.decodeIfPresent(String.self, forKey: .parentId)
            ?? decodedTaxonomy.defaultParentId(for: decodedRank)
        self.commonName = try container.decode(String.self, forKey: .commonName)
        self.chineseName = try container.decode(String.self, forKey: .chineseName)
        self.scientificName = try container.decode(String.self, forKey: .scientificName)
        self.category = try container.decode(String.self, forKey: .category)
        self.taxonomy = decodedTaxonomy
        self.iucnStatus = try container.decodeIfPresent(IUCNStatus.self, forKey: .iucnStatus) ?? .dd
        self.depthRangeMeters = try container.decodeIfPresent(String.self, forKey: .depthRangeMeters) ?? "0 - 50m"
        self.maxSizeCm = try container.decodeIfPresent(Double.self, forKey: .maxSizeCm) ?? 30.0
        self.habitat = try container.decodeIfPresent(String.self, forKey: .habitat) ?? ""
        self.description = try container.decodeIfPresent(String.self, forKey: .description) ?? ""
        self.identificationMarkers = try container.decodeIfPresent([String].self, forKey: .identificationMarkers) ?? []
        self.hazardLevel = try container.decodeIfPresent(HazardLevel.self, forKey: .hazardLevel) ?? .harmless
        self.hazardWarning = try container.decodeIfPresent(String.self, forKey: .hazardWarning)
        self.regions = try container.decodeIfPresent([String].self, forKey: .regions) ?? []
        self.colorPalette = try container.decodeIfPresent([String].self, forKey: .colorPalette) ?? ["#0077BE", "#FFFFFF"]
        self.heroSymbol = try container.decodeIfPresent(String.self, forKey: .heroSymbol) ?? "fish.fill"
    }

    func withInheritedProfile(description fallbackDescription: String, habitat fallbackHabitat: String) -> Taxon {
        var copy = self
        if copy.description.isEmpty {
            copy.description = fallbackDescription
        }
        if copy.habitat.isEmpty {
            copy.habitat = fallbackHabitat
        }
        return copy
    }

    var primaryColor: Color {
        guard let firstHex = colorPalette.first else { return .cyan }
        return Color(hex: firstHex)
    }

    var secondaryColor: Color {
        guard colorPalette.count > 1 else { return .blue }
        return Color(hex: colorPalette[1])
    }

    var formattedMaxSize: String {
        if maxSizeCm >= 100 {
            return String(format: "%.1f m", maxSizeCm / 100.0)
        } else {
            return String(format: "%.0f cm", maxSizeCm)
        }
    }
}

typealias MarineSpecies = Taxon

// MARK: - Family Ecological Profile Metadata

struct FamilyProfile: Codable, Hashable {
    let id: String
    let familyName: String
    let commonName: String
    let chineseName: String
    let description: String
    let habitat: String
}

// MARK: - Catalog Root Wrapper

struct MarineSpeciesCatalog: Codable {
    let version: String
    let taxonomySource: String
    let updatedAt: String
    let families: [FamilyProfile]?
    let species: [Taxon]
}

// MARK: - CoreML Inference Prediction Result

struct SpeciesPrediction: Identifiable, Hashable {
    var id: String { species.id }
    let species: Taxon
    let confidence: Double
    let rank: Int

    var confidencePercentage: String {
        String(format: "%.1f%%", confidence * 100.0)
    }

    var confidenceLevelDescription: String {
        switch confidence {
        case 0.75...: return "High Confidence Match"
        case 0.40..<0.75: return "Likely Match"
        default: return "Possible Taxon Match"
        }
    }
}

// MARK: - Hex Color Helper

extension Color {
    init(hex: String) {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var int: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&int)
        let r, g, b: UInt64
        switch cleaned.count {
        case 6:
            (r, g, b) = ((int >> 16) & 0xFF, (int >> 8) & 0xFF, int & 0xFF)
        default:
            (r, g, b) = (0, 140, 200)
        }
        self.init(
            .sRGB,
            red: Double(r) / 255.0,
            green: Double(g) / 255.0,
            blue: Double(b) / 255.0,
            opacity: 1.0
        )
    }
}
