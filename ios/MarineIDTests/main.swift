import Foundation

do {
    try FieldGuideCatalogTests.runAll()
} catch {
    fputs("❌ Test Failure: \(error)\n", stderr)
    exit(1)
}
