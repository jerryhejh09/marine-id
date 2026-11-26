import Foundation

do {
    try FieldGuideCatalogTests.runAll()
    try ScanEngineTests.runAll()
    try SubjectSegmentationTests.runAll()
    try LogbookSightingTests.runAll()
    try DiveRollAndEXIFTests.runAll()
} catch {
    fputs("❌ Test Failure: \(error)\n", stderr)
    exit(1)
}
