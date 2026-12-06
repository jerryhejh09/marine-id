import Foundation
import UIKit
import CoreGraphics
import CoreML
import Vision

struct BenchmarkCase {
    let label: String
    let path: String
    /// Accepted Taxon IDs (or "UNRECOGNIZED" for negative anchors like divers/empty water)
    let expectedIds: Set<String>
}

@main
struct SimEvalHarness {
    static func main() throws {
        let appBundlePath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "."
        let appBundle = Bundle(path: appBundlePath) ?? .main

        let encURL = appBundle.url(forResource: "SAM2TinyImageEncoder", withExtension: "mlmodelc")
        let pmtURL = appBundle.url(forResource: "SAM2TinyPromptEncoder", withExtension: "mlmodelc")
        let decURL = appBundle.url(forResource: "SAM2TinyMaskDecoder", withExtension: "mlmodelc")
        let clsURL = appBundle.url(forResource: "MarineSpeciesClassifier", withExtension: "mlmodelc")
        let catURL = appBundle.url(forResource: "marine_species", withExtension: "json")

        let catalog = SpeciesCatalogService(catalogURL: catURL)
        let engine = try clsURL.map { try ScanEngine(catalog: catalog, compiledModelURL: $0) } ?? ScanEngine(catalog: catalog)
        let seg = SubjectSegmentationService(
            useSAM2CoreML: true,
            sam2EncoderURL: encURL,
            sam2PromptEncoderURL: pmtURL,
            sam2MaskDecoderURL: decURL
        )

        var cases: [BenchmarkCase] = []

        // Dataset A: User's real dive photos (if present in /tmp/MarineIDPhotos)
        let userDir = "/tmp/MarineIDPhotos"
        let userSpecs: [(String, String, Set<String>)] = [
            ("User Lionfish", "5A073BBA-EA38-4F69-BB7D-47D6E73D065C-1277-0000018448DEEB5F_tmp.JPG", ["pterois_volitans", "dendrochirus_zebra"]),
            ("User Blue Soft Coral", "LRG_DSC03469.JPG", ["dendronephthya_hemprichi", "heliopora_coerulea", "xenia_umbellata", "nephthea_chabrolii"]),
            ("User Scuba Photographer (Neg)", "LRG_DSC04553.JPG", ["UNRECOGNIZED"]),
            ("User Giant Sea Fan", "LRG_DSC04732.jpg", ["annella_mollis", "ellisella_ceratophyta"]),
            ("User Staghorn Coral #1", "LRG_DSC04748.JPG", ["acropora_cervicornis", "acropora_hyacinthus"]),
            ("User Staghorn Coral #2", "LRG_DSC04760.JPG", ["acropora_cervicornis", "acropora_hyacinthus"]),
            ("User White Giant Frogfish", "temp 2.PNG", ["antennarius_commerson", "antennarius_pictus", "antennarius_maculatus"]),
            ("User Black-Blue Nudibranch", "temp 3.PNG", ["glossodoris_cincta", "nembrotha_kubaryana", "chromodoris_annae", "chromodoris_lochi", "chromodoris_elisabethina"]),
            ("User Glossodoris Nudibranch", "temp.jpg", ["glossodoris_cincta", "goniobranchus_coi", "goniobranchus_kuniei"]),
            ("User Moray Eel Portrait", "temp.PNG", ["gymnothorax_javanicus"]),
            ("User Anemonefish", "temp 4.PNG", ["amphiprion_clarkii", "amphiprion_ocellaris", "amphiprion_percula", "genus_amphiprion"]),
            ("User Green Sea Turtle", "watermark_02-12-2018_01-40-03PM.jpg", ["chelonia_mydas"]),
            ("User Pink Soft Coral #1", "temp 2 copy.PNG", ["dendronephthya_hemprichi"]),
            ("User Pink Soft Coral #2", "temp 3 copy.PNG", ["dendronephthya_hemprichi"]),
        ]
        for (lbl, f, ids) in userSpecs {
            let p = "\(userDir)/\(f)"
            if FileManager.default.fileExists(atPath: p) {
                cases.append(BenchmarkCase(label: lbl, path: p, expectedIds: ids))
            }
        }

        // Dataset B: Unseen research-grade iNaturalist underwater photos (if present in /tmp/MarineIDBenchmark)
        let benchDir = "/tmp/MarineIDBenchmark"
        let unseenSpecs: [(String, String, Set<String>)] = [
            ("Unseen Lionfish", "unseen_lionfish.jpg", ["pterois_volitans"]),
            ("Unseen Giant Frogfish", "unseen_frogfish.jpg", ["antennarius_commerson"]),
            ("Unseen Giant Moray Eel", "unseen_moray.jpg", ["gymnothorax_javanicus"]),
            ("Unseen Dorid Nudibranch", "unseen_nudibranch.jpg", ["glossodoris_cincta"]),
            ("Unseen Green Sea Turtle", "unseen_green_turtle.jpg", ["chelonia_mydas"]),
            ("Unseen Ocellaris Clownfish", "unseen_clownfish.jpg", ["amphiprion_ocellaris", "amphiprion_percula", "genus_amphiprion"]),
            ("Unseen Reef Manta Ray", "unseen_manta.jpg", ["mobula_alfredi", "family_mobulidae"]),
            ("Unseen Whale Shark", "unseen_whale_shark.jpg", ["rhincodon_typus"]),
        ]
        for (lbl, f, ids) in unseenSpecs {
            let p = "\(benchDir)/\(f)"
            if FileManager.default.fileExists(atPath: p) {
                cases.append(BenchmarkCase(label: lbl, path: p, expectedIds: ids))
            }
        }

        var passed = 0
        var total = 0
        for tc in cases {
            total += 1
            let data = try Data(contentsOf: URL(fileURLWithPath: tc.path))
            let items = DiveRollScanCoordinator.processBatch(
                photoDataItems: [data],
                catalog: catalog,
                scanEngine: engine,
                segmentationService: seg
            )
            guard let item = items.first, let m = item.subjectMask else {
                print("FAIL | \(tc.label) | no mask")
                continue
            }
            let actualId = item.selectedTaxon?.id ?? "UNRECOGNIZED"
            let actualName = item.selectedTaxon.map { "\($0.commonName) (\(String(format: "%.1f%%", item.selectedConfidence * 100)))" }
                ?? "UNRECOGNIZED (neg=\(item.scanResult.leadingNegativeAnchorId ?? "lowConf") \(String(format: "%.1f%%", item.scanResult.negativeAnchorProbability * 100)))"
            let b = m.tightBoundingBox
            let ok = tc.expectedIds.contains(actualId)
            if ok { passed += 1 }
            let icon = ok ? "PASS" : "FAIL"
            let top2 = item.scanResult.rawTopCandidates.prefix(2).map { "\($0.taxon.commonName):\(String(format: "%.0f%%", $0.confidence * 100))" }.joined(separator: ", ")
            print(String(format: "%@ | %-30s | box=(%.2f,%.2f %.2fx%.2f) | got=%@ | top=[%@]",
                         icon, (tc.label as NSString).utf8String!, b.x, b.y, b.width, b.height, actualName, top2))
        }
        print(String(format: "SCORE: %d/%d (%.1f%%)", passed, total, total > 0 ? Double(passed) / Double(total) * 100.0 : 0.0))
        if passed < total {
            exit(1)
        }
    }
}
