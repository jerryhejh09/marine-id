import CoreLocation
import SwiftUI

struct DiveRollScanSheetView: View {
    @State var items: [DiveRollItem]
    @Environment(\.dismiss) private var dismiss

    @ObservedObject private var persistence = PersistenceController.shared
    @ObservedObject private var locationService = LocationService.shared
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var sharedDiveSiteName: String = ""
    @State private var sharedDepthMeters: Double = 12.0
    @State private var editingItemIndex: Int?
    @State private var isSaving = false

    private var selectedCount: Int {
        items.filter { $0.isSelectedForLogging && $0.selectedTaxon != nil }.count
    }

    var body: some View {
        NavigationStack {
            List {
                Section("Shared Dive Metadata") {
                    TextField("Dive Site / Reef Name (e.g. Blue Corner, Palau)", text: $sharedDiveSiteName)

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Shared Depth")
                            Spacer()
                            Text(String(format: "%.1f m", sharedDepthMeters))
                                .monospacedDigit()
                                .foregroundColor(.blue)
                        }
                        Slider(value: $sharedDepthMeters, in: 0...60, step: 0.5)
                    }
                }

                Section("Dive Roll Queue (\(items.count) Photos)") {
                    ForEach(items.indices, id: \.self) { idx in
                        diveRollRow(index: idx)
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Dive Roll Scan")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
            .safeAreaInset(edge: .bottom) {
                Button {
                    saveAllSelected()
                } label: {
                    HStack {
                        Image(systemName: "square.and.arrow.down.on.square.fill")
                        Text("Save \(selectedCount) Sighting\(selectedCount == 1 ? "" : "s") to Logbook")
                            .fontWeight(.bold)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .background(
                        selectedCount > 0 ? Color.blue : Color.gray,
                        in: RoundedRectangle(cornerRadius: 16, style: .continuous)
                    )
                    .foregroundColor(.white)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                }
                .disabled(selectedCount == 0 || isSaving)
                .background(.ultraThinMaterial)
            }
            .sheet(
                isPresented: Binding(
                    get: { editingItemIndex != nil },
                    set: { if !$0 { editingItemIndex = nil } }
                )
            ) {
                if let idx = editingItemIndex, items.indices.contains(idx) {
                    DiveRollItemEditorView(item: $items[idx])
                }
            }
        }
    }

    private func diveRollRow(index: Int) -> some View {
        let item = items[index]
        return HStack(spacing: 12) {
            Button {
                if item.selectedTaxon != nil {
                    items[index].isSelectedForLogging.toggle()
                }
            } label: {
                Image(systemName: item.isSelectedForLogging ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .foregroundColor(
                        item.isSelectedForLogging ? .blue : (item.selectedTaxon == nil ? .gray.opacity(0.4) : .secondary)
                    )
            }
            .buttonStyle(.plain)

            Image(uiImage: item.thumbnailUIImage)
                .resizable()
                .scaledToFill()
                .frame(width: 56, height: 56)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            Button {
                editingItemIndex = index
            } label: {
                VStack(alignment: .leading, spacing: 3) {
                    if let taxon = item.selectedTaxon {
                        HStack(spacing: 6) {
                            Text(taxon.commonName)
                                .font(.subheadline.weight(.bold))
                                .foregroundColor(.primary)
                                .lineLimit(1)
                            Text(String(format: "%.0f%%", item.selectedConfidence * 100.0))
                                .font(.caption2.weight(.bold).monospacedDigit())
                                .foregroundColor(.teal)
                        }
                        Text("\(taxon.rank.displayName) • \(item.identificationSource.displayLabel)")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    } else {
                        Text("Unrecognized — Tap to Refine Mask")
                            .font(.subheadline.weight(.semibold))
                            .foregroundColor(.orange)
                        Text("Tap to drag Subject Mask or override Taxon")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }

                    HStack(spacing: 8) {
                        if let captureDate = item.exifMetadata.captureDate {
                            Label(captureDate.formatted(date: .abbreviated, time: .shortened), systemImage: "clock.fill")
                                .font(.caption2)
                                .foregroundColor(.blue)
                        } else {
                            Text("No EXIF Time")
                                .font(.caption2)
                                .foregroundColor(.secondary)
                        }

                        if let coords = item.exifMetadata.formattedCoordinates {
                            Label(coords, systemImage: "location.fill")
                                .font(.caption2.monospacedDigit())
                                .foregroundColor(.teal)
                                .lineLimit(1)
                        }
                    }
                }
            }
            .buttonStyle(.plain)

            Spacer()

            Image(systemName: "slider.horizontal.3")
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .padding(.vertical, 4)
    }

    private func saveAllSelected() {
        isSaving = true
        let coord = locationService.currentLocation?.coordinate
        _ = DiveRollScanCoordinator.saveSelectedItems(
            items,
            sharedDiveSiteName: sharedDiveSiteName,
            sharedDepthMeters: sharedDepthMeters,
            fallbackLatitude: coord?.latitude,
            fallbackLongitude: coord?.longitude,
            persistence: persistence
        )
        dismiss()
    }
}

// MARK: - Per-Photo Mask & Taxon Refinement Sheet

private struct DiveRollItemEditorView: View {
    @Binding var item: DiveRollItem
    @Environment(\.dismiss) private var dismiss
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var searchQuery = ""
    @State private var isShowingManualPicker = false
    private let segmentationService = SubjectSegmentationService()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    SubjectMaskPhotoView(
                        image: item.fullUIImage,
                        subjectMask: item.subjectMask
                    ) { prompt in
                        let cg = item.cgImage
                        let segService = segmentationService
                        let engine = VisionClassifierService.shared.scanEngine
                        Task.detached(priority: .userInitiated) {
                            let newMask = try? segService.segment(cgImage: cg, prompt: prompt)
                            let targetCG = newMask?.croppedCGImage ?? cg
                            let newScan = engine.scan(cgImage: targetCG)
                            await MainActor.run {
                                item.subjectMask = newMask
                                item.scanResult = newScan
                                if let primary = newScan.primaryTaxon {
                                    item.selectedTaxon = primary
                                    item.selectedConfidence = newScan.primaryConfidence
                                    item.identificationSource = .aiMatched
                                    item.isSelectedForLogging = true
                                } else {
                                    item.selectedTaxon = nil
                                    item.selectedConfidence = 0.0
                                    item.isSelectedForLogging = false
                                }
                            }
                        }
                    }

                    if !item.scanResult.rawTopCandidates.isEmpty || item.scanResult.primaryTaxon != nil {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Scan Candidates")
                                .font(.headline)
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 8) {
                                    if case .higherRankFallback(let rankTaxon, let aggConf, _) = item.scanResult.outcome {
                                        let isSelected = item.selectedTaxon?.id == rankTaxon.id
                                        Button {
                                            item.selectedTaxon = rankTaxon
                                            item.selectedConfidence = aggConf
                                            item.identificationSource = .aiMatched
                                            item.isSelectedForLogging = true
                                        } label: {
                                            HStack(spacing: 5) {
                                                Text("\(rankTaxon.rank.displayName): \(rankTaxon.commonName)")
                                                    .font(.caption.weight(.semibold))
                                                Text(String(format: "%.1f%%", aggConf * 100.0))
                                                    .font(.caption2.monospacedDigit())
                                            }
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 6)
                                            .background(isSelected ? Color.teal : Color.secondary.opacity(0.15), in: Capsule())
                                            .foregroundColor(isSelected ? .white : .primary)
                                        }
                                    }

                                    ForEach(item.scanResult.rawTopCandidates) { candidate in
                                        let isSelected = item.selectedTaxon?.id == candidate.taxon.id
                                        Button {
                                            item.selectedTaxon = candidate.taxon
                                            item.selectedConfidence = candidate.confidence
                                            item.identificationSource = (candidate.rank == 1 && item.scanResult.primaryTaxon?.id == candidate.taxon.id)
                                                ? .aiMatched
                                                : .candidateSelected
                                            item.isSelectedForLogging = true
                                        } label: {
                                            HStack(spacing: 5) {
                                                Text(candidate.taxon.commonName)
                                                    .font(.caption.weight(.semibold))
                                                Text(candidate.confidencePercentage)
                                                    .font(.caption2.monospacedDigit())
                                            }
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 6)
                                            .background(isSelected ? Color.blue : Color.secondary.opacity(0.15), in: Capsule())
                                            .foregroundColor(isSelected ? .white : .primary)
                                        }
                                    }
                                }
                            }
                        }
                        .padding(14)
                        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    }

                    Button {
                        isShowingManualPicker = true
                    } label: {
                        Label("Search Field Guide (Manual Override)", systemImage: "magnifyingglass")
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color.blue.opacity(0.14), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .foregroundColor(.blue)
                            .font(.subheadline.weight(.semibold))
                    }
                }
                .padding(16)
            }
            .navigationTitle(item.selectedTaxon?.commonName ?? "Refine Photo")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .sheet(isPresented: $isShowingManualPicker) {
                let trimmed = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let matches = catalog.allTaxa.filter { taxon in
                    guard !trimmed.isEmpty else { return taxon.rank == .species }
                    return taxon.commonName.lowercased().contains(trimmed)
                        || taxon.chineseName.lowercased().contains(trimmed)
                        || taxon.scientificName.lowercased().contains(trimmed)
                }
                NavigationStack {
                    List(matches) { taxon in
                        Button {
                            item.selectedTaxon = taxon
                            item.selectedConfidence = 1.0
                            item.identificationSource = .manualOverride
                            item.isSelectedForLogging = true
                            isShowingManualPicker = false
                        } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(taxon.commonName).font(.subheadline.weight(.semibold))
                                Text("\(taxon.chineseName) • \(taxon.scientificName)")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                    .searchable(text: $searchQuery, prompt: "Search Field Guide")
                    .navigationTitle("Manual Override")
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Cancel") { isShowingManualPicker = false }
                        }
                    }
                }
            }
        }
    }
}
