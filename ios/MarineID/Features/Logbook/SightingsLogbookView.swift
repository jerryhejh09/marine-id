import SwiftUI

private final class LogbookThumbnailCache {
    static let shared = LogbookThumbnailCache()
    private let cache = NSCache<NSString, UIImage>()

    func image(forKey key: String) -> UIImage? {
        cache.object(forKey: key as NSString)
    }

    func setImage(_ image: UIImage, forKey key: String) {
        cache.setObject(image, forKey: key as NSString)
    }
}

private struct SightingThumbnailView: View {
    let fileName: String?
    @State private var thumbnail: UIImage?

    var body: some View {
        Group {
            if let thumbnail = thumbnail {
                Image(uiImage: thumbnail)
                    .resizable()
                    .scaledToFill()
            } else {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(Color.blue.opacity(0.16))
                    .overlay(Image(systemName: "fish.fill").foregroundColor(.blue))
            }
        }
        .frame(width: 64, height: 64)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .task(id: fileName) {
            guard let name = fileName else {
                thumbnail = nil
                return
            }
            if let cached = LogbookThumbnailCache.shared.image(forKey: name) {
                thumbnail = cached
                return
            }
            let loaded = await Task.detached(priority: .utility) { () -> UIImage? in
                guard let full = PersistenceController.shared.loadSightingPhoto(named: name) else {
                    return nil
                }
                return full.preparingThumbnail(of: CGSize(width: 128, height: 128)) ?? full
            }.value
            if let img = loaded {
                LogbookThumbnailCache.shared.setImage(img, forKey: name)
                thumbnail = img
            }
        }
    }
}

struct SightingsLogbookView: View {
    @ObservedObject private var persistence = PersistenceController.shared
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var selectedRecordForDetail: SightingRecordMO?

    private var summary: LogbookSummary {
        persistence.logbookSummary(catalog: catalog)
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    summaryStatsHeader
                }
                .listRowInsets(EdgeInsets())
                .listRowBackground(Color.clear)

                if persistence.sightings.isEmpty {
                    Section {
                        VStack(spacing: 12) {
                            Image(systemName: "book.closed.circle.fill")
                                .font(.system(size: 48))
                                .foregroundColor(.secondary)
                            Text("No Marine Sightings Logged Yet")
                                .font(.headline)
                            Text("Identify marine fauna with the camera or browse the Field Guide to record your first dive sighting.")
                                .font(.caption)
                                .foregroundColor(.secondary)
                                .multilineTextAlignment(.center)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 32)
                    }
                } else {
                    Section("Chronological Dive Log") {
                        ForEach(persistence.sightings) { record in
                            sightingRow(record)
                                .contentShape(Rectangle())
                                .onTapGesture {
                                    selectedRecordForDetail = record
                                }
                        }
                        .onDelete { offsets in
                            offsets.map { persistence.sightings[$0] }.forEach(persistence.deleteSighting)
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Sightings Logbook")
            .sheet(item: $selectedRecordForDetail) { record in
                if let taxon = catalog.taxon(forId: record.taxonId) {
                    SpeciesDetailSheetView(
                        species: taxon,
                        prediction: SpeciesPrediction(species: taxon, confidence: record.confidence, rank: 1),
                        capturedImage: persistence.loadSightingPhoto(named: record.fullPhotoFileName ?? record.thumbnailFileName),
                        initialIdentificationSource: record.identificationSource,
                        isReadOnlyLogbookView: true
                    )
                }
            }
        }
    }

    private var summaryStatsHeader: some View {
        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
            statBox(
                value: "\(summary.uniqueSpeciesCount)",
                label: "Unique Species",
                icon: "fish.fill",
                color: .teal
            )
            statBox(
                value: "\(summary.higherRankSightingsCount)",
                label: "Higher-Rank Sightings",
                icon: "point.3.connected.trianglepath.dotted",
                color: .indigo
            )
            statBox(
                value: "\(summary.totalSightingsCount)",
                label: "Total Sightings",
                icon: "camera.viewfinder",
                color: .blue
            )
            statBox(
                value: "\(summary.threatenedSightingsCount)",
                label: "Threatened Taxa",
                icon: "shield.lefthalf.filled",
                color: .orange
            )
        }
        .padding(.vertical, 8)
    }

    private func statBox(value: String, label: String, icon: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Image(systemName: icon)
                    .foregroundColor(color)
                Spacer()
                Text(value)
                    .font(.title3.weight(.heavy).monospacedDigit())
            }
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundColor(.secondary)
                .lineLimit(1)
        }
        .padding(12)
        .frame(maxWidth: .infinity)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func sightingRow(_ record: SightingRecordMO) -> some View {
        HStack(alignment: .top, spacing: 12) {
            SightingThumbnailView(fileName: record.thumbnailFileName ?? record.fullPhotoFileName)

            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(record.commonName)
                        .font(.subheadline.weight(.bold))
                    Spacer()
                    Text(record.timestamp, style: .date)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }

                HStack(spacing: 6) {
                    Text(record.scientificName)
                        .font(.caption.italic())
                        .foregroundColor(.secondary)
                        .lineLimit(1)

                    Text(record.taxonRank.displayName.uppercased())
                        .font(.system(size: 9, weight: .heavy))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(
                            record.taxonRank == .species ? Color.teal.opacity(0.18) : Color.indigo.opacity(0.18),
                            in: Capsule()
                        )
                        .foregroundColor(record.taxonRank == .species ? .teal : .indigo)
                }

                HStack(spacing: 8) {
                    if record.depthMeters > 0 {
                        Label(String(format: "%.1fm", record.depthMeters), systemImage: "arrow.down.to.line")
                            .font(.caption2.weight(.semibold))
                            .foregroundColor(.blue)
                    }

                    Label(record.identificationSource.displayLabel, systemImage: record.identificationSource.badgeIcon)
                        .font(.caption2.weight(.medium))
                        .foregroundColor(.secondary)
                        .lineLimit(1)

                    if let locName = record.locationName {
                        Label(locName, systemImage: "mappin.and.ellipse")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                    } else if let coords = record.formattedCoordinates {
                        Label(coords, systemImage: "location.fill")
                            .font(.caption2.monospacedDigit())
                            .foregroundColor(.secondary)
                    }
                }

                if !record.notes.isEmpty {
                    Text(record.notes)
                        .font(.caption)
                        .foregroundColor(.primary.opacity(0.85))
                        .lineLimit(2)
                        .padding(.top, 2)
                }
            }
        }
        .padding(.vertical, 4)
    }
}
