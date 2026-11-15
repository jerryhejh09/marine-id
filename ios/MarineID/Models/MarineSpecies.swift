import Foundation
import SwiftUI

// MARK: - Taxonomic Hierarchy

struct Taxonomy: Codable, Hashable {
    let kingdom: String
    let phylum: String
    let className: String
    let order: String
    let family: String
    let genus: String
    let species: String

    var ranks: [(label: String, value: String)] {
        [
            ("Kingdom", kingdom),
            ("Phylum", phylum),
            ("Class", className),
            ("Order", order),
            ("Family", family),
            ("Genus", genus),
            ("Species", species)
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
        case .caution: return "exclamationmark.I"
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

// MARK: - Marine Species Domain Model

struct MarineSpecies: Codable, Identifiable, Hashable {
    let id: String
    let inatTaxonId: Int
    let commonName: String
    let chineseName: String
    let scientificName: String
    let category: String
    let taxonomy: Taxonomy
    let iucnStatus: IUCNStatus
    let depthRangeMeters: String
    let maxSizeCm: Double
    let habitat: String
    let description: String
    let identificationMarkers: [String]
    let hazardLevel: HazardLevel
    let hazardWarning: String?
    let regions: [String]
    let colorPalette: [String]
    let heroSymbol: String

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

// MARK: - Catalog Root Wrapper

struct MarineSpeciesCatalog: Codable {
    let version: String
    let taxonomySource: String
    let updatedAt: String
    let species: [MarineSpecies]
}

// MARK: - CoreML Inference Prediction Result

struct SpeciesPrediction: Identifiable, Hashable {
    var id: String { species.id }
    let species: MarineSpecies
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
