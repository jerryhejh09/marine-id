import Foundation
#if canImport(XCTest)
import XCTest
#endif

struct FieldGuideCatalogTests {
    static func runAll() throws {
        try testUnifiedTaxonHierarchyAndChildLookup()
        try testTier2TaxonInheritsFamilyEcologicalProfile()
        try testBilingualSearchAndFilters()
        print("✅ All FieldGuideCatalogTests passed")
    }

    static func testUnifiedTaxonHierarchyAndChildLookup() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))

        // 1. Family node exists with rank == .family and neutral hazardLevel
        guard let family = catalog.taxon(forId: "family_pomacentridae") else {
            throw TestError("Expected family_pomacentridae Taxon in catalog")
        }
        try expectEqual(family.rank, .family, "Family rank")
        try expectEqual(family.scientificName, "Pomacentridae", "Family scientific name")
        try expectEqual(family.commonName, "Damselfishes & Clownfish", "Family common name from FamilyProfile")
        try expectEqual(family.hazardLevel, .harmless, "Synthesized family defaults to harmless")

        // 2. Genus node exists with rank == .genus and parentId == family.id
        guard let genus = catalog.taxon(forId: "genus_amphiprion") else {
            throw TestError("Expected genus_amphiprion Taxon in catalog")
        }
        try expectEqual(genus.rank, .genus, "Genus rank")
        try expectEqual(genus.parentId, "family_pomacentridae", "Genus parentId points to Family")

        // 3. Tier 1 Species node exists with rank == .species, tier == .tier1, and parentId == genus.id
        guard let species = catalog.taxon(forId: "amphiprion_ocellaris") else {
            throw TestError("Expected amphiprion_ocellaris Taxon in catalog")
        }
        try expectEqual(species.rank, .species, "Species rank")
        try expectEqual(species.tier, .tier1, "Clownfish is Tier 1")
        try expectEqual(species.parentId, "genus_amphiprion", "Species parentId points to Genus")

        // 4. Indexed lookup by rank and parentId (childTaxa returns genera for a family, species for a genus)
        let allFamilies = catalog.taxa(ofRank: .family)
        try expectTrue(allFamilies.contains(where: { $0.id == "family_pomacentridae" }), "Indexed families lookup")

        let familyChildGenera = catalog.childTaxa(underTaxonId: "family_pomacentridae")
        try expectTrue(
            familyChildGenera.contains(where: { $0.id == "genus_amphiprion" && $0.rank == .genus }),
            "Family childTaxa returns member genus_amphiprion"
        )

        let genusChildSpecies = catalog.childTaxa(underTaxonId: "genus_amphiprion")
        try expectTrue(
            genusChildSpecies.contains(where: { $0.id == "amphiprion_ocellaris" }),
            "Genus childTaxa includes amphiprion_ocellaris"
        )
        try expectTrue(
            genusChildSpecies.contains(where: { $0.id == "amphiprion_percula" }),
            "Genus childTaxa includes Tier 2 amphiprion_percula"
        )

        let familyMemberSpecies = catalog.memberSpecies(underTaxonId: "family_pomacentridae")
        try expectTrue(familyMemberSpecies.count >= 3, "Family memberSpecies aggregates all species across child genera")
    }

    static func testTier2TaxonInheritsFamilyEcologicalProfile() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))

        guard let family = catalog.taxon(forId: "family_pomacentridae") else {
            throw TestError("Expected family_pomacentridae in catalog")
        }
        guard let percula = catalog.taxon(forId: "amphiprion_percula") else {
            throw TestError("Expected Tier 2 species amphiprion_percula in catalog")
        }

        try expectEqual(percula.tier, .tier2, "amphiprion_percula should be Tier 2")
        try expectEqual(percula.description, family.description, "Tier 2 species inherits parent Family description")
        try expectEqual(percula.habitat, family.habitat, "Tier 2 species inherits parent Family habitat")
        try expectTrue(!percula.description.isEmpty, "Inherited description is non-empty")
    }

    static func testBilingualSearchAndFilters() throws {
        let catalog = SpeciesCatalogService(catalogURL: URL(fileURLWithPath: "data/marine_species.json"))

        // Search by English common name
        let englishHits = catalog.filterSpecies(query: "Ocellaris Clownfish")
        try expectEqual(englishHits.map(\.id), ["amphiprion_ocellaris"], "English query matches Ocellaris Clownfish")

        // Search by Chinese name
        let chineseHits = catalog.filterSpecies(query: "蓝环章鱼")
        try expectEqual(chineseHits.map(\.id), ["hapalochlaena_lunulata"], "Chinese query matches Blue-ringed Octopus")

        // Search by Latin scientific name
        let latinHits = catalog.filterSpecies(query: "Rhincodon typus")
        try expectEqual(latinHits.map(\.id), ["rhincodon_typus"], "Scientific name query matches Whale Shark")

        // Search by Family name
        let familyHits = catalog.filterSpecies(query: "Pomacentridae")
        try expectTrue(familyHits.count >= 3, "Family query matches all Pomacentridae species")

        // Filter by threatened + category
        let threatenedSharks = catalog.filterSpecies(
            query: "",
            category: "Sharks & Rays",
            threatenedOnly: true,
            hazardousOnly: false
        )
        try expectTrue(!threatenedSharks.isEmpty, "Threatened Sharks & Rays returns results")
        try expectTrue(
            threatenedSharks.allSatisfy { $0.category == "Sharks & Rays" && $0.iucnStatus.isThreatened },
            "All filtered items match category and IUCN threatened status"
        )

        // Filter by hazardous only
        let hazardousOnly = catalog.filterSpecies(query: "", category: "All", threatenedOnly: false, hazardousOnly: true)
        try expectTrue(
            hazardousOnly.allSatisfy { $0.hazardLevel != .harmless },
            "All hazardous filter results are non-harmless"
        )
    }
}

#if canImport(XCTest)
final class FieldGuideCatalogXCTests: XCTestCase {
    func testAllFieldGuideCatalogBehaviors() throws {
        try FieldGuideCatalogTests.runAll()
    }
}
#endif

struct TestError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func expectEqual<T: Equatable>(_ actual: T, _ expected: T, _ message: String) throws {
    if actual != expected {
        throw TestError("FAIL [\(message)]: expected (\(expected)), got (\(actual))")
    }
}

func expectTrue(_ condition: Bool, _ message: String) throws {
    if !condition {
        throw TestError("FAIL [\(message)]: expected true, got false")
    }
}
