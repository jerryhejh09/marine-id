import SwiftUI

struct SightingsLogbookView: View {
    @ObservedObject private var persistence = PersistenceController.shared
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var selectedSpeciesForDetail: MarineSpecies?

    private var uniqueSpeciesCount: Int {
        Set(persistence.sightings.map(\.speciesId)).count
    }

    private var threatenedSightingsCount: Int {
        persistence.sightings.filter { record in
            catalog.species(forId: record.speciesId)?.iucnStatus.isThreatened == true
        }.count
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
                            Text("Identify marine fauna with the camera or browse the Marine Guide to record your first dive sighting.")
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
                            Button {
                                if let sp = catalog.species(forId: record.speciesId) {
                                    selectedSpeciesForDetail = sp
                                }
                            } label: {
                                sightingRow(record)
                            }
                            .buttonStyle(.plain)
                        }
                        .onDelete { offsets in
                            offsets.map { persistence.sightings[$0] }.forEach(persistence.deleteSighting)
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Sightings Logbook")
            .sheet(item: $selectedSpeciesForDetail) { sp in
                SpeciesDetailSheetView(species: sp, prediction: nil, capturedImage: nil)
            }
        }
    }

    private var summaryStatsHeader: some View {
        HStack(spacing: 12) {
            statBox(value: "\(persistence.sightings.count)", label: "Sightings", icon: "camera.viewfinder", color: .blue)
            statBox(value: "\(uniqueSpeciesCount)", label: "Unique Taxa", icon: "fish.fill", color: .teal)
            statBox(value: "\(threatenedSightingsCount)", label: "Threatened", icon: "shield.lefthalf.filled", color: .orange)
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
        }
        .padding(12)
        .frame(maxWidth: .infinity)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func sightingRow(_ record: SightingRecordMO) -> some View {
        HStack(alignment: .top, spacing: 12) {
            if let uiImage = persistence.loadSightingPhoto(named: record.photoFileName) {
                Image(uiImage: uiImage)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 64, height: 64)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            } else {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(Color.blue.opacity(0.2))
                    .frame(width: 64, height: 64)
                    .overlay(Image(systemName: "fish.fill").foregroundColor(.blue))
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(record.commonName)
                        .font(.subheadline.weight(.bold))
                    Spacer()
                    Text(record.timestamp, style: .date)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }

                Text(record.scientificName)
                    .font(.caption.italic())
                    .foregroundColor(.secondary)

                HStack(spacing: 10) {
                    Label(String(format: "%.1fm", record.depthMeters), systemImage: "arrow.down.to.line")
                        .font(.caption2.weight(.semibold))
                        .foregroundColor(.blue)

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
