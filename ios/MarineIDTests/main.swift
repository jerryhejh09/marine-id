import Foundation

do {
    try FieldGuideCatalogTests.runAll()
    try ScanEngineTests.runAll()
} catch {
    fputs("❌ Test Failure: \(error)\n", stderr)
    exit(1)
}
