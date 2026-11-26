import Foundation
import ImageIO

struct PhotoEXIFMetadata: Equatable, Hashable {
    let captureDate: Date?
    let latitude: Double?
    let longitude: Double?
    let altitudeMeters: Double?

    static let empty = PhotoEXIFMetadata(
        captureDate: nil,
        latitude: nil,
        longitude: nil,
        altitudeMeters: nil
    )

    var hasCoordinates: Bool {
        latitude != nil && longitude != nil
    }

    var formattedCoordinates: String? {
        guard let lat = latitude, let lon = longitude else { return nil }
        let latDir = lat >= 0 ? "N" : "S"
        let lonDir = lon >= 0 ? "E" : "W"
        return String(format: "%.4f° %@, %.4f° %@", abs(lat), latDir, abs(lon), lonDir)
    }
}

enum EXIFExtractor {
    private static let exifDateFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone.current
        formatter.dateFormat = "yyyy:MM:dd HH:mm:ss"
        return formatter
    }()

    static func extractMetadata(from imageData: Data) -> PhotoEXIFMetadata {
        guard let source = CGImageSourceCreateWithData(imageData as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else {
            return .empty
        }

        let exifDict = properties[kCGImagePropertyExifDictionary] as? [CFString: Any]
        let tiffDict = properties[kCGImagePropertyTIFFDictionary] as? [CFString: Any]
        let gpsDict = properties[kCGImagePropertyGPSDictionary] as? [CFString: Any]

        let rawDateString = (exifDict?[kCGImagePropertyExifDateTimeOriginal] as? String)
            ?? (exifDict?[kCGImagePropertyExifDateTimeDigitized] as? String)
            ?? (tiffDict?[kCGImagePropertyTIFFDateTime] as? String)
        let captureDate = rawDateString.flatMap { parseEXIFDate($0) }

        var latitude: Double? = nil
        var longitude: Double? = nil
        var altitudeMeters: Double? = nil

        if let gps = gpsDict {
            if let rawLat = numericValue(gps[kCGImagePropertyGPSLatitude]) {
                let latRef = (gps[kCGImagePropertyGPSLatitudeRef] as? String)?.uppercased()
                latitude = (latRef == "S") ? -abs(rawLat) : abs(rawLat)
            }
            if let rawLon = numericValue(gps[kCGImagePropertyGPSLongitude]) {
                let lonRef = (gps[kCGImagePropertyGPSLongitudeRef] as? String)?.uppercased()
                longitude = (lonRef == "W") ? -abs(rawLon) : abs(rawLon)
            }
            if let rawAlt = numericValue(gps[kCGImagePropertyGPSAltitude]) {
                let altRef = (gps[kCGImagePropertyGPSAltitudeRef] as? Int) ?? 0
                altitudeMeters = (altRef == 1) ? -abs(rawAlt) : abs(rawAlt)
            }
        }

        return PhotoEXIFMetadata(
            captureDate: captureDate,
            latitude: latitude,
            longitude: longitude,
            altitudeMeters: altitudeMeters
        )
    }

    private static func parseEXIFDate(_ string: String) -> Date? {
        let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        return exifDateFormatter.date(from: trimmed)
    }

    private static func numericValue(_ value: Any?) -> Double? {
        if let num = value as? NSNumber {
            return num.doubleValue
        }
        if let str = value as? String {
            return Double(str)
        }
        return nil
    }
}
