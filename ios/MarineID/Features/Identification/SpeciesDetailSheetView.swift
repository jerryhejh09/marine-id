import CoreLocation
import SwiftUI

struct SpeciesDetailSheetView: View {
    let species: Taxon
    let prediction: SpeciesPrediction?
    let capturedImage: UIImage?
    var scanResult: ScanResult? = nil
    var initialSubjectMask: SubjectMask? = nil
    var initialIdentificationSource: IdentificationSource = .aiMatched
    var initialEXIFMetadata: PhotoEXIFMetadata? = nil
    var openManualOverrideOnAppear: Bool = false
    var isReadOnlyLogbookView: Bool = false

    @Environment(\.dismiss) private var dismiss
    @ObservedObject private var persistence = PersistenceController.shared
    @ObservedObject private var locationService = LocationService.shared
    @ObservedObject private var catalog = SpeciesCatalogService.shared
    @ObservedObject private var classifier = VisionClassifierService.shared

    @State private var activeTaxon: Taxon?
    @State private var activeCandidateConfidence: Double?
    @State private var activeIdentificationSource: IdentificationSource?
    @State private var currentScanResult: ScanResult?
    @State private var currentSubjectMask: SubjectMask?
    @State private var isShowingLogModal = false
    @State private var isShowingManualOverridePicker = false
    @State private var manualOverrideSearchQuery = ""
    @State private var didSaveSighting = false
    @State private var diveSiteName = ""
    @State private var depthMeters: Double = 10.0
    @State private var diverNotes = ""

    private var effectiveScanResult: ScanResult? {
        currentScanResult ?? scanResult
    }

    private var effectiveSubjectMask: SubjectMask? {
        currentSubjectMask ?? initialSubjectMask
    }

    private var effectiveIdentificationSource: IdentificationSource {
        activeIdentificationSource ?? initialIdentificationSource
    }

    private var displayedTaxon: Taxon {
        activeTaxon ?? species
    }

    private var displayedConfidence: Double? {
        if let candidateConf = activeCandidateConfidence {
            return candidateConf
        }
        if displayedTaxon.id == species.id {
            return prediction?.confidence
        }
        return nil
    }

    private var directChildTaxa: [Taxon] {
        catalog.childTaxa(underTaxonId: displayedTaxon.id)
    }

    private var memberSpeciesList: [Taxon] {
        catalog.memberSpecies(underTaxonId: displayedTaxon.id)
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    heroHeaderCard

                    if let photo = capturedImage {
                        if isReadOnlyLogbookView {
                            Image(uiImage: photo)
                                .resizable()
                                .scaledToFit()
                                .frame(maxWidth: .infinity)
                                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                        } else {
                            interactiveSubjectMaskSection(photo: photo)
                        }
                    }

                    if !isReadOnlyLogbookView, let scan = effectiveScanResult {
                        scanCandidatesAndOverrideCard(for: scan)
                    }

                    if let scan = effectiveScanResult,
                       case .higherRankFallback(let rankTaxon, let aggregatedConfidence, let members) = scan.outcome {
                        higherRankFallbackCard(
                            rankTaxon: rankTaxon,
                            aggregatedConfidence: aggregatedConfidence,
                            memberCandidates: members
                        )
                    }

                    if let warning = displayedTaxon.hazardWarning, displayedTaxon.hazardLevel != .harmless {
                        hazardAlertBanner(warning: warning)
                    }

                    quickMetricsRow

                    if displayedTaxon.rank == .species {
                        iucnConservationCard
                    }

                    descriptionAndHabitatSection

                    if !displayedTaxon.identificationMarkers.isEmpty {
                        identificationMarkersSection
                    }

                    if !directChildTaxa.isEmpty || !memberSpeciesList.isEmpty {
                        childTaxaSection
                    }

                    taxonomicHierarchySection

                    if !displayedTaxon.regions.isEmpty {
                        regionsSection
                    }
                }
                .padding(16)
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle(displayedTaxon.commonName)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    if activeTaxon != nil && activeTaxon?.id != species.id {
                        Button {
                            activeTaxon = nil
                            activeCandidateConfidence = nil
                            activeIdentificationSource = nil
                        } label: {
                            Label("Back", systemImage: "chevron.left")
                        }
                    } else {
                        Button("Close") { dismiss() }
                    }
                }
                if !isReadOnlyLogbookView {
                    ToolbarItem(placement: .navigationBarTrailing) {
                        Button {
                            isShowingLogModal = true
                        } label: {
                            Label(
                                didSaveSighting ? "Logged" : "Log Sighting",
                                systemImage: didSaveSighting ? "checkmark.circle.fill" : "plus.viewfinder"
                            )
                            .font(.subheadline.weight(.semibold))
                        }
                        .disabled(didSaveSighting || isUnrecognizedWithoutOverride)
                    }
                }
            }
            .safeAreaInset(edge: .bottom) {
                if !isReadOnlyLogbookView {
                    logSightingBottomBar
                }
            }
            .onAppear {
                if openManualOverrideOnAppear && !isShowingManualOverridePicker {
                    isShowingManualOverridePicker = true
                }
            }
            .sheet(isPresented: $isShowingLogModal) {
                logSightingFormSheet
            }
            .sheet(isPresented: $isShowingManualOverridePicker) {
                manualOverrideFieldGuideSheet
            }
        }
    }

    // MARK: - Hero Header

    private var heroHeaderCard: some View {
        ZStack(alignment: .bottomLeading) {
            LinearGradient(
                colors: [displayedTaxon.primaryColor, displayedTaxon.secondaryColor, Color.black.opacity(0.85)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .frame(minHeight: 190)

            HStack(alignment: .bottom, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text(displayedTaxon.rank.displayName.uppercased())
                            .font(.caption2.weight(.heavy))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.cyan.opacity(0.32), in: Capsule())
                            .foregroundColor(.white)

                        Text(displayedTaxon.category.uppercased())
                            .font(.caption2.weight(.heavy))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.22), in: Capsule())
                            .foregroundColor(.white)

                        if displayedTaxon.rank == .species {
                            Text(displayedTaxon.tier == .tier1 ? "TIER 1 FEATURED" : "TIER 2 • FAMILY PROFILE")
                                .font(.caption2.weight(.semibold))
                                .foregroundColor(.white.opacity(0.85))
                        }
                    }

                    Text(displayedTaxon.commonName)
                        .font(.title2.weight(.bold))
                        .foregroundColor(.white)

                    Text(displayedTaxon.chineseName)
                        .font(.subheadline.weight(.medium))
                        .foregroundColor(.white.opacity(0.92))

                    Text(displayedTaxon.scientificName)
                        .font(.subheadline.italic())
                        .foregroundColor(.white.opacity(0.85))

                    if let conf = displayedConfidence {
                        let currentPred = SpeciesPrediction(species: displayedTaxon, confidence: conf, rank: 1)
                        HStack(spacing: 8) {
                            ProgressView(value: currentPred.confidence)
                                .tint(.cyan)
                                .frame(width: 100)
                            Text("\(currentPred.confidencePercentage) • \(currentPred.confidenceLevelDescription)")
                                .font(.caption.weight(.semibold))
                                .foregroundColor(.cyan)
                        }
                        .padding(.top, 4)
                    }
                }

                Spacer()

                Image(systemName: displayedTaxon.heroSymbol)
                    .font(.system(size: 48, weight: .bold))
                    .foregroundColor(.white.opacity(0.3))
            }
            .padding(20)
        }
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
    }

    // MARK: - Interactive Subject Mask & Re-Scan Section

    private func interactiveSubjectMaskSection(photo: UIImage) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Subject Mask Segmentation (Tap or Drag Box)", systemImage: "viewfinder.rectangular")
                .font(.headline)

            SubjectMaskPhotoView(
                image: photo,
                subjectMask: effectiveSubjectMask
            ) { prompt in
                classifier.segmentAndScanImage(photo, prompt: prompt) { newMask, newScan in
                    currentSubjectMask = newMask
                    currentScanResult = newScan
                    if let newPrimary = newScan.primaryTaxon {
                        activeTaxon = newPrimary
                        activeCandidateConfidence = newScan.primaryConfidence
                        activeIdentificationSource = .aiMatched
                    } else {
                        activeTaxon = nil
                        activeCandidateConfidence = nil
                        activeIdentificationSource = nil
                    }
                }
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Scan Candidate Switcher & Field Guide Manual Override

    @ViewBuilder
    private func scanCandidatesAndOverrideCard(for scan: ScanResult) -> some View {
        let candidates = scan.rawTopCandidates
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Identification Source: \(effectiveIdentificationSource.displayLabel)", systemImage: effectiveIdentificationSource.badgeIcon)
                    .font(.caption.weight(.bold))
                    .foregroundColor(.blue)
                Spacer()
                Button {
                    isShowingManualOverridePicker = true
                } label: {
                    Label("Manual Override", systemImage: "magnifyingglass")
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.blue.opacity(0.14), in: Capsule())
                        .foregroundColor(.blue)
                }
            }

            if !candidates.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(candidates) { candidate in
                            let isSelected = displayedTaxon.id == candidate.taxon.id
                            Button {
                                activeTaxon = candidate.taxon
                                activeCandidateConfidence = candidate.confidence
                                activeIdentificationSource = (candidate.rank == 1 && scan.primaryTaxon?.id == candidate.taxon.id)
                                    ? .aiMatched
                                    : .candidateSelected
                            } label: {
                                HStack(spacing: 5) {
                                    Text("#\(candidate.rank) \(candidate.taxon.commonName)")
                                        .font(.caption2.weight(.semibold))
                                    Text(candidate.confidencePercentage)
                                        .font(.caption2.monospacedDigit())
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(
                                    isSelected ? Color.blue : Color.secondary.opacity(0.14),
                                    in: Capsule()
                                )
                                .foregroundColor(isSelected ? .white : .primary)
                            }
                        }
                    }
                }
            }
        }
        .padding(14)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var manualOverrideFieldGuideSheet: some View {
        let trimmed = manualOverrideSearchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let matchingTaxa: [Taxon] = catalog.allTaxa.filter { taxon in
            guard !trimmed.isEmpty else { return taxon.rank == .species }
            return taxon.commonName.lowercased().contains(trimmed)
                || taxon.chineseName.lowercased().contains(trimmed)
                || taxon.scientificName.lowercased().contains(trimmed)
                || taxon.taxonomy.family.lowercased().contains(trimmed)
        }
        return NavigationStack {
            List(matchingTaxa) { taxon in
                Button {
                    activeTaxon = taxon
                    activeCandidateConfidence = nil
                    activeIdentificationSource = .manualOverride
                    isShowingManualOverridePicker = false
                } label: {
                    HStack(spacing: 12) {
                        Circle()
                            .fill(taxon.primaryColor)
                            .frame(width: 12, height: 12)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(taxon.commonName)
                                .font(.subheadline.weight(.semibold))
                                .foregroundColor(.primary)
                            Text("\(taxon.chineseName) • \(taxon.scientificName)")
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                        Text(taxon.rank.displayName.uppercased())
                            .font(.system(size: 9, weight: .heavy))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.blue.opacity(0.14), in: Capsule())
                            .foregroundColor(.blue)
                    }
                }
            }
            .searchable(text: $manualOverrideSearchQuery, prompt: "Search English, Chinese, or Latin Taxon")
            .navigationTitle("Manual Field Guide Override")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { isShowingManualOverridePicker = false }
                }
            }
        }
    }

    // MARK: - Higher-Rank Fallback Banner & Contributing Candidates

    private func higherRankFallbackCard(
        rankTaxon: Taxon,
        aggregatedConfidence: Double,
        memberCandidates: [TaxonCandidate]
    ) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "point.3.connected.trianglepath.dotted")
                    .foregroundColor(.teal)
                    .font(.headline)
                Text("HIGHER-RANK FALLBACK (\(rankTaxon.rank.displayName.uppercased()))")
                    .font(.caption.weight(.heavy))
                    .foregroundColor(.teal)
                Spacer()
                Text(String(format: "%.1f%% Aggregated", aggregatedConfidence * 100.0))
                    .font(.caption.weight(.bold).monospacedDigit())
                    .foregroundColor(.teal)
            }

            Text("No single species reached the 60% threshold, but \(memberCandidates.count) candidate species in \(rankTaxon.scientificName) sum to ≥50%. You can log honestly at this \(rankTaxon.rank.displayName) rank or select a specific candidate below:")
                .font(.footnote)
                .foregroundColor(.secondary)

            ForEach(memberCandidates) { candidate in
                Button {
                    activeTaxon = candidate.taxon
                    activeCandidateConfidence = candidate.confidence
                    activeIdentificationSource = .candidateSelected
                } label: {
                    HStack(spacing: 10) {
                        Circle()
                            .fill(candidate.taxon.primaryColor)
                            .frame(width: 10, height: 10)
                        Text(candidate.taxon.commonName)
                            .font(.subheadline.weight(.semibold))
                            .foregroundColor(.primary)
                        Text("(\(candidate.taxon.scientificName))")
                            .font(.caption.italic())
                            .foregroundColor(.secondary)
                        Spacer()
                        Text(candidate.confidencePercentage)
                            .font(.caption.weight(.bold).monospacedDigit())
                            .foregroundColor(.teal)
                        Image(systemName: "chevron.right")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
                    .padding(.vertical, 4)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(14)
        .background(Color.teal.opacity(0.12), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(Color.teal.opacity(0.45), lineWidth: 1)
        )
    }

    // MARK: - Hazard Alert

    private func hazardAlertBanner(warning: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: displayedTaxon.hazardLevel.iconName)
                .font(.title2.weight(.bold))
                .foregroundColor(displayedTaxon.hazardLevel.color)

            VStack(alignment: .leading, spacing: 4) {
                Text("MARINE SAFETY ALERT: \(displayedTaxon.hazardLevel.rawValue.uppercased())")
                    .font(.caption.weight(.heavy))
                    .foregroundColor(displayedTaxon.hazardLevel.color)
                Text(warning)
                    .font(.footnote)
                    .foregroundColor(.primary)
            }
        }
        .padding(14)
        .background(
            displayedTaxon.hazardLevel.color.opacity(0.14),
            in: RoundedRectangle(cornerRadius: 16, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(displayedTaxon.hazardLevel.color.opacity(0.5), lineWidth: 1)
        )
    }

    // MARK: - Metrics Row

    private var quickMetricsRow: some View {
        HStack(spacing: 12) {
            metricTile(icon: "arrow.up.and.down.circle.fill", title: "Depth Range", value: displayedTaxon.depthRangeMeters, tint: .blue)
            metricTile(icon: "ruler.fill", title: "Max Size", value: displayedTaxon.formattedMaxSize, tint: .teal)
            metricTile(icon: displayedTaxon.hazardLevel.iconName, title: "Hazard", value: displayedTaxon.hazardLevel.rawValue, tint: displayedTaxon.hazardLevel.color)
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
                Text(displayedTaxon.iucnStatus.fullName)
                    .font(.caption.weight(.bold))
                    .foregroundColor(displayedTaxon.iucnStatus.badgeColor)
            }

            HStack(spacing: 6) {
                ForEach(IUCNStatus.allCases) { status in
                    let isSelected = (status == displayedTaxon.iucnStatus)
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
            HStack {
                Text(displayedTaxon.tier == .tier2 ? "Family Ecological Overview (\(displayedTaxon.taxonomy.family))" : "Field Overview")
                    .font(.headline)
                Spacer()
                if displayedTaxon.tier == .tier2 {
                    Text("Inherited from Family")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.blue.opacity(0.14), in: Capsule())
                        .foregroundColor(.blue)
                }
            }
            Text(displayedTaxon.description)
                .font(.subheadline)
                .foregroundColor(.primary)

            Divider()

            Label("Habitat & Ecology", systemImage: "water.waves")
                .font(.subheadline.weight(.semibold))
                .foregroundColor(.blue)
            Text(displayedTaxon.habitat)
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

            ForEach(displayedTaxon.identificationMarkers, id: \.self) { marker in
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

    // MARK: - Child Taxa Section (For Family & Genus Pages)

    private var childTaxaSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            if displayedTaxon.rank == .family && !directChildTaxa.isEmpty {
                Label("Member Genera in \(displayedTaxon.scientificName) (\(directChildTaxa.count))", systemImage: "point.3.connected.trianglepath.dotted")
                    .font(.subheadline.weight(.semibold))
                    .foregroundColor(.secondary)

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(directChildTaxa) { genusTaxon in
                            Button {
                                activeTaxon = genusTaxon
                                activeCandidateConfidence = nil
                                activeIdentificationSource = .manualOverride
                            } label: {
                                Text(genusTaxon.scientificName)
                                    .font(.caption.italic().weight(.semibold))
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 6)
                                    .background(Color.cyan.opacity(0.15), in: Capsule())
                                    .foregroundColor(.blue)
                            }
                        }
                    }
                }
                Divider()
            }

            Label("Member Species in \(displayedTaxon.scientificName) (\(memberSpeciesList.count))", systemImage: "fish.fill")
                .font(.headline)

            ForEach(memberSpeciesList) { member in
                Button {
                    activeTaxon = member
                    activeCandidateConfidence = nil
                    activeIdentificationSource = .manualOverride
                } label: {
                    HStack(spacing: 12) {
                        Circle()
                            .fill(member.primaryColor)
                            .frame(width: 12, height: 12)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(member.commonName)
                                .font(.subheadline.weight(.semibold))
                                .foregroundColor(.primary)
                            Text("\(member.chineseName) • \(member.scientificName)")
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                        Text(member.iucnStatus.rawValue)
                            .font(.caption2.weight(.bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(member.iucnStatus.badgeColor, in: Capsule())
                            .foregroundColor(.white)
                        Image(systemName: "chevron.right")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    .padding(.vertical, 4)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Taxonomic Hierarchy (With Tap Navigation to Family/Genus)

    private var taxonomicHierarchySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Taxonomic Hierarchy", systemImage: "list.bullet.indent")
                .font(.headline)

            ForEach(Array(displayedTaxon.taxonomy.ranks.enumerated()), id: \.offset) { index, item in
                HStack {
                    Text(item.label)
                        .font(.caption.weight(.semibold))
                        .foregroundColor(.secondary)
                        .frame(width: 72, alignment: .leading)

                    if let targetId = item.targetTaxonId,
                       let linkedTaxon = catalog.taxon(forId: targetId),
                       linkedTaxon.id != displayedTaxon.id {
                        Button {
                            activeTaxon = linkedTaxon
                            activeCandidateConfidence = nil
                            activeIdentificationSource = .manualOverride
                        } label: {
                            HStack(spacing: 4) {
                                Text(item.value)
                                    .font(index >= 5 ? .subheadline.italic().weight(.semibold) : .subheadline.weight(.semibold))
                                    .foregroundColor(.blue)
                                Image(systemName: "arrow.up.forward.circle.fill")
                                    .font(.caption)
                                    .foregroundColor(.blue)
                            }
                        }
                    } else {
                        Text(item.value)
                            .font(index >= 5 ? .subheadline.italic().weight(.medium) : .subheadline.weight(.medium))
                    }
                    Spacer()
                }
                if index < displayedTaxon.taxonomy.ranks.count - 1 {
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
                    ForEach(displayedTaxon.regions, id: \.self) { region in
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

    private var isUnrecognizedWithoutOverride: Bool {
        guard let scan = effectiveScanResult, case .unrecognized = scan.outcome else {
            return false
        }
        return activeTaxon == nil
    }

    private var logSightingBottomBar: some View {
        Button {
            isShowingLogModal = true
        } label: {
            HStack {
                Image(systemName: didSaveSighting ? "checkmark.seal.fill" : (isUnrecognizedWithoutOverride ? "xmark.octagon.fill" : "book.closed.fill"))
                Text(
                    didSaveSighting
                        ? "Saved to Sightings Logbook"
                        : (isUnrecognizedWithoutOverride
                            ? "Unrecognized Scan — Select a Species First"
                            : "Save \(displayedTaxon.rank.displayName) Sighting to Logbook")
                )
                .fontWeight(.bold)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .background(
                didSaveSighting ? Color.green : (isUnrecognizedWithoutOverride ? Color.gray : Color.blue),
                in: RoundedRectangle(cornerRadius: 16, style: .continuous)
            )
            .foregroundColor(.white)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
        }
        .disabled(didSaveSighting || isUnrecognizedWithoutOverride)
        .background(.ultraThinMaterial)
    }

    // MARK: - Log Sighting Form Sheet

    private var logSightingFormSheet: some View {
        NavigationStack {
            Form {
                Section("Taxon (\(displayedTaxon.rank.displayName))") {
                    HStack {
                        Text(displayedTaxon.commonName)
                            .fontWeight(.semibold)
                        Spacer()
                        Text(displayedTaxon.scientificName)
                            .italic()
                            .foregroundColor(.secondary)
                    }
                    HStack {
                        Label("Identification Source", systemImage: effectiveIdentificationSource.badgeIcon)
                            .foregroundColor(.secondary)
                        Spacer()
                        Text(effectiveIdentificationSource.displayLabel)
                            .fontWeight(.semibold)
                            .foregroundColor(.blue)
                    }
                    Button("Choose Different Taxon from Field Guide") {
                        isShowingLogModal = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                            isShowingManualOverridePicker = true
                        }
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
                    if let exifCoords = initialEXIFMetadata?.formattedCoordinates {
                        HStack {
                            Label("Photo EXIF GPS", systemImage: "photo.badge.checkmark")
                            Spacer()
                            Text(exifCoords)
                                .font(.caption.monospacedDigit())
                                .foregroundColor(.teal)
                        }
                    } else if let loc = locationService.currentLocation {
                        HStack {
                            Label("Offline GPS Fix", systemImage: "location.fill")
                            Spacer()
                            Text(String(format: "%.4f, %.4f", loc.coordinate.latitude, loc.coordinate.longitude))
                                .font(.caption.monospacedDigit())
                                .foregroundColor(.secondary)
                        }
                    }
                    if let exifDate = initialEXIFMetadata?.captureDate {
                        HStack {
                            Label("EXIF Capture Time", systemImage: "clock.fill")
                            Spacer()
                            Text(exifDate.formatted(date: .abbreviated, time: .shortened))
                                .font(.caption)
                                .foregroundColor(.blue)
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
                        let imageToSave = capturedImage ?? SpeciesCatalogService.shared.renderSpecimenSampleImage(for: displayedTaxon)
                        let coord = locationService.currentLocation?.coordinate
                        let savedConfidence: Double = {
                            if effectiveIdentificationSource == .manualOverride {
                                return displayedConfidence ?? 1.0
                            }
                            return displayedConfidence ?? prediction?.confidence ?? 1.0
                        }()
                        persistence.addSighting(
                            species: displayedTaxon,
                            confidence: savedConfidence,
                            identificationSource: effectiveIdentificationSource,
                            image: imageToSave,
                            thumbnailImage: effectiveSubjectMask?.croppedImage,
                            latitude: initialEXIFMetadata?.latitude ?? coord?.latitude,
                            longitude: initialEXIFMetadata?.longitude ?? coord?.longitude,
                            locationName: diveSiteName,
                            depthMeters: depthMeters,
                            notes: diverNotes,
                            timestamp: initialEXIFMetadata?.captureDate ?? Date()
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
