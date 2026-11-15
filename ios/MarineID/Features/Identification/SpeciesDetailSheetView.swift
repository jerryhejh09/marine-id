import CoreLocation
import SwiftUI

struct SpeciesDetailSheetView: View {
    let species: MarineSpecies
    let prediction: SpeciesPrediction?
    let capturedImage: UIImage?

    @Environment(\.dismiss) private var dismiss
    @ObservedObject private var persistence = PersistenceController.shared
    @ObservedObject private var locationService = LocationService.shared

    @State private var isShowingLogModal = false
    @State private var didSaveSighting = false
    @State private var diveSiteName = ""
    @State private var depthMeters: Double = 10.0
    @State private var diverNotes = ""

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    heroHeaderCard

                    if let warning = species.hazardWarning, species.hazardLevel != .harmless {
                        hazardAlertBanner(warning: warning)
                    }

                    quickMetricsRow

                    iucnConservationCard

                    descriptionAndHabitatSection

                    identificationMarkersSection

                    taxonomicHierarchySection

                    regionsSection
                }
                .padding(16)
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle(species.commonName)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    Button("Close") { dismiss() }
                }
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button {
                        isShowingLogModal = true
                    } label: {
                        Label(didSaveSighting ? "Logged" : "Log Sighting", systemImage: didSaveSighting ? "checkmark.circle.fill" : "plus.viewfinder")
                            .font(.subheadline.weight(.semibold))
                    }
                    .disabled(didSaveSighting)
                }
            }
            .safeAreaInset(edge: .bottom) {
                logSightingBottomBar
            }
            .sheet(isPresented: $isShowingLogModal) {
                logSightingFormSheet
            }
        }
    }

    // MARK: - Hero Header

    private var heroHeaderCard: some View {
        ZStack(alignment: .bottomLeading) {
            LinearGradient(
                colors: [species.primaryColor, species.secondaryColor, Color.black.opacity(0.85)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .frame(minHeight: 190)

            HStack(alignment: .bottom, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text(species.category.uppercased())
                            .font(.caption2.weight(.heavy))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.22), in: Capsule())
                            .foregroundColor(.white)

                        Text("iNat #\(species.inatTaxonId)")
                            .font(.caption2.monospacedDigit())
                            .foregroundColor(.white.opacity(0.8))
                    }

                    Text(species.commonName)
                        .font(.title2.weight(.bold))
                        .foregroundColor(.white)

                    Text(species.chineseName)
                        .font(.subheadline.weight(.medium))
                        .foregroundColor(.white.opacity(0.92))

                    Text(species.scientificName)
                        .font(.subheadline.italic())
                        .foregroundColor(.white.opacity(0.85))

                    if let prediction = prediction {
                        HStack(spacing: 8) {
                            ProgressView(value: prediction.confidence)
                                .tint(.cyan)
                                .frame(width: 100)
                            Text("\(prediction.confidencePercentage) • \(prediction.confidenceLevelDescription)")
                                .font(.caption.weight(.semibold))
                                .foregroundColor(.cyan)
                        }
                        .padding(.top, 4)
                    }
                }

                Spacer()

                Image(systemName: species.heroSymbol)
                    .font(.system(size: 48, weight: .bold))
                    .foregroundColor(.white.opacity(0.3))
            }
            .padding(20)
        }
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
    }

    // MARK: - Hazard Alert

    private func hazardAlertBanner(warning: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: species.hazardLevel.iconName)
                .font(.title2.weight(.bold))
                .foregroundColor(species.hazardLevel.color)

            VStack(alignment: .leading, spacing: 4) {
                Text("MARINE SAFETY ALERT: \(species.hazardLevel.rawValue.uppercased())")
                    .font(.caption.weight(.heavy))
                    .foregroundColor(species.hazardLevel.color)
                Text(warning)
                    .font(.footnote)
                    .foregroundColor(.primary)
            }
        }
        .padding(14)
        .background(
            species.hazardLevel.color.opacity(0.14),
            in: RoundedRectangle(cornerRadius: 16, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(species.hazardLevel.color.opacity(0.5), lineWidth: 1)
        )
    }

    // MARK: - Metrics Row

    private var quickMetricsRow: some View {
        HStack(spacing: 12) {
            metricTile(icon: "arrow.up.and.down.circle.fill", title: "Depth Range", value: species.depthRangeMeters, tint: .blue)
            metricTile(icon: "ruler.fill", title: "Max Size", value: species.formattedMaxSize, tint: .teal)
            metricTile(icon: species.hazardLevel.iconName, title: "Hazard", value: species.hazardLevel.rawValue, tint: species.hazardLevel.color)
        }
    }

    private func metricTile(icon: String, title: String, value: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Image(systemName: icon)
                .font(.headline)
                .foregroundColor(tint)
            Text(title)
                .font(.caption2)
                .foregroundColor(.secondary)
            Text(value)
                .font(.subheadline.weight(.bold))
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    // MARK: - IUCN Red List Card

    private var iucnConservationCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("IUCN Red List Status", systemImage: "globe.asia.australia.fill")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text(species.iucnStatus.fullName)
                    .font(.caption.weight(.bold))
                    .foregroundColor(species.iucnStatus.badgeColor)
            }

            HStack(spacing: 6) {
                ForEach(IUCNStatus.allCases) { status in
                    let isSelected = (status == species.iucnStatus)
                    Text(status.rawValue)
                        .font(.caption.weight(.heavy))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                        .background(
                            isSelected ? status.badgeColor : Color.secondary.opacity(0.15),
                            in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                        )
                        .foregroundColor(isSelected ? .white : .secondary)
                }
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Description & Habitat

    private var descriptionAndHabitatSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Field Overview")
                .font(.headline)
            Text(species.description)
                .font(.subheadline)
                .foregroundColor(.primary)

            Divider()

            Label("Habitat & Ecology", systemImage: "water.waves")
                .font(.subheadline.weight(.semibold))
                .foregroundColor(.blue)
            Text(species.habitat)
                .font(.subheadline)
                .foregroundColor(.secondary)
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Identification Markers

    private var identificationMarkersSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Key Visual Diagnostic Markers", systemImage: "eye.fill")
                .font(.headline)

            ForEach(species.identificationMarkers, id: \.self) { marker in
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: "checkmark.seal.fill")
                        .foregroundColor(.cyan)
                        .font(.subheadline)
                        .padding(.top, 2)
                    Text(marker)
                        .font(.subheadline)
                }
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Taxonomic Hierarchy

    private var taxonomicHierarchySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Taxonomic Hierarchy", systemImage: "list.bullet.indent")
                .font(.headline)

            ForEach(Array(species.taxonomy.ranks.enumerated()), id: \.offset) { index, item in
                HStack {
                    Text(item.label)
                        .font(.caption.weight(.semibold))
                        .foregroundColor(.secondary)
                        .frame(width: 72, alignment: .leading)
                    Text(item.value)
                        .font(index >= 5 ? .subheadline.italic().weight(.medium) : .subheadline.weight(.medium))
                    Spacer()
                }
                if index < species.taxonomy.ranks.count - 1 {
                    Divider()
                }
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Geographic Regions

    private var regionsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Biogeographic Distribution", systemImage: "map.fill")
                .font(.headline)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(species.regions, id: \.self) { region in
                        Text(region)
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Color.blue.opacity(0.12), in: Capsule())
                            .foregroundColor(.blue)
                    }
                }
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Bottom Action Bar

    private var logSightingBottomBar: some View {
        Button {
            isShowingLogModal = true
        } label: {
            HStack {
                Image(systemName: didSaveSighting ? "checkmark.seal.fill" : "book.closed.fill")
                Text(didSaveSighting ? "Saved to Sightings Logbook" : "Save Sighting to Field Logbook")
                    .fontWeight(.bold)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .background(didSaveSighting ? Color.green : Color.blue, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            .foregroundColor(.white)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
        }
        .disabled(didSaveSighting)
        .background(.ultraThinMaterial)
    }

    // MARK: - Log Sighting Form Sheet

    private var logSightingFormSheet: some View {
        NavigationStack {
            Form {
                Section("Species") {
                    HStack {
                        Text(species.commonName)
                            .fontWeight(.semibold)
                        Spacer()
                        Text(species.scientificName)
                            .italic()
                            .foregroundColor(.secondary)
                    }
                }

                Section("Dive & Location Metadata") {
                    TextField("Dive Site / Reef Name (e.g. Blue Corner, Palau)", text: $diveSiteName)
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Depth")
                            Spacer()
                            Text(String(format: "%.1f meters", depthMeters))
                                .monospacedDigit()
                                .foregroundColor(.blue)
                        }
                        Slider(value: $depthMeters, in: 0...60, step: 0.5)
                    }
                    if let loc = locationService.currentLocation {
                        HStack {
                            Label("Offline GPS Fix", systemImage: "location.fill")
                            Spacer()
                            Text(String(format: "%.4f, %.4f", loc.coordinate.latitude, loc.coordinate.longitude))
                                .font(.caption.monospacedDigit())
                                .foregroundColor(.secondary)
                        }
                    }
                }

                Section("Field Notes") {
                    TextField("Behavior, water temp, current, or companion sightings...", text: $diverNotes, axis: .vertical)
                        .lineLimit(3...6)
                }
            }
            .navigationTitle("Log Marine Sighting")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { isShowingLogModal = false }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        let imageToSave = capturedImage ?? SpeciesCatalogService.shared.renderSpecimenSampleImage(for: species)
                        let coord = locationService.currentLocation?.coordinate
                        persistence.addSighting(
                            species: species,
                            confidence: prediction?.confidence ?? 1.0,
                            image: imageToSave,
                            latitude: coord?.latitude,
                            longitude: coord?.longitude,
                            locationName: diveSiteName,
                            depthMeters: depthMeters,
                            notes: diverNotes
                        )
                        didSaveSighting = true
                        isShowingLogModal = false
                    }
                    .fontWeight(.bold)
                }
            }
        }
    }
}
