import AVFoundation
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Live AVFoundation Camera Preview Wrapper

struct CameraPreviewLayerView: UIViewRepresentable {
    let session: AVCaptureSession

    final class VideoPreviewView: UIView {
        override class var layerClass: AnyClass {
            AVCaptureVideoPreviewLayer.self
        }

        var videoPreviewLayer: AVCaptureVideoPreviewLayer {
            layer as! AVCaptureVideoPreviewLayer
        }
    }

    func makeUIView(context: Context) -> VideoPreviewView {
        let view = VideoPreviewView()
        view.backgroundColor = .black
        view.videoPreviewLayer.session = session
        view.videoPreviewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: VideoPreviewView, context: Context) {
        uiView.videoPreviewLayer.session = session
    }
}

// MARK: - Sheet Selection Context

struct ScanSheetSelection: Identifiable {
    let id = UUID()
    let taxon: Taxon
    let prediction: SpeciesPrediction?
    let scanResult: ScanResult?
    var identificationSource: IdentificationSource = .aiMatched
    var exifMetadata: PhotoEXIFMetadata? = nil
    var openManualOverrideOnAppear: Bool = false
}

struct DiveRollBatchPresentation: Identifiable {
    let id = UUID()
    let items: [DiveRollItem]
}

// MARK: - Main Camera & On-Device Identification View

struct CameraIdentifyView: View {
    @StateObject private var cameraController = CameraSessionController()
    @ObservedObject private var classifier = VisionClassifierService.shared
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var selectedPhotoItems: [PhotosPickerItem] = []
    @State private var isShowingFileImporter = false
    @State private var isProcessingPhotos = false
    @State private var simulatorImportAlertMessage: String?
    @State private var capturedPhotoEXIF: PhotoEXIFMetadata?
    @State private var activeSheetSelection: ScanSheetSelection?
    @State private var activeDiveRollBatch: DiveRollBatchPresentation?

    var body: some View {
        NavigationStack {
            ZStack {
                // Background Viewfinder or Simulator Underwater Feed
                viewfinderLayer
                    .ignoresSafeArea()

                // HUD Overlays
                VStack(spacing: 12) {
                    topStatusHeader

                    if cameraController.isUsingSimulatorMode {
                        simulatorSpecimenSelectorStrip
                    }

                    Spacer()

                    // Three-State Scan HUD Card
                    if let latestScan = classifier.latestScan {
                        threeStateScanCard(for: latestScan)
                    }

                    // Bottom Camera Controls
                    bottomCameraControlBar
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)

                if isProcessingPhotos {
                    ZStack {
                        Color.black.opacity(0.45).ignoresSafeArea()
                        VStack(spacing: 12) {
                            ProgressView()
                                .progressViewStyle(.circular)
                                .tint(.cyan)
                                .scaleEffect(1.3)
                            Text("Scanning with BioCLIP + SAM 2...")
                                .font(.subheadline.weight(.semibold))
                                .foregroundColor(.white)
                        }
                        .padding(24)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    }
                }
            }
            .navigationBarHidden(true)
            .onAppear {
                cameraController.checkPermissionsAndSetup()
                LocationService.shared.requestCurrentLocation()
            }
            .onChange(of: selectedPhotoItems) { newItems in
                guard !newItems.isEmpty else { return }
                Task {
                    var loadedPayloads: [Data] = []
                    for item in newItems {
                        if let data = try? await item.loadTransferable(type: Data.self) {
                            loadedPayloads.append(data)
                        }
                    }
                    await handleImportedPhotoPayloads(loadedPayloads)
                    await MainActor.run {
                        selectedPhotoItems = []
                    }
                }
            }
            .fileImporter(
                isPresented: $isShowingFileImporter,
                allowedContentTypes: [.image],
                allowsMultipleSelection: true
            ) { result in
                guard case .success(let urls) = result, !urls.isEmpty else { return }
                Task {
                    var loadedPayloads: [Data] = []
                    for url in urls {
                        let didAccess = url.startAccessingSecurityScopedResource()
                        defer { if didAccess { url.stopAccessingSecurityScopedResource() } }
                        if let data = try? Data(contentsOf: url) {
                            loadedPayloads.append(data)
                        }
                    }
                    await handleImportedPhotoPayloads(loadedPayloads)
                }
            }
            .sheet(item: $activeSheetSelection) { selection in
                SpeciesDetailSheetView(
                    species: selection.taxon,
                    prediction: selection.prediction,
                    capturedImage: cameraController.capturedImage,
                    scanResult: selection.scanResult,
                    initialSubjectMask: classifier.activeSubjectMask,
                    initialIdentificationSource: selection.identificationSource,
                    initialEXIFMetadata: selection.exifMetadata,
                    openManualOverrideOnAppear: selection.openManualOverrideOnAppear
                )
            }
            .sheet(item: $activeDiveRollBatch) { batch in
                DiveRollScanSheetView(items: batch.items)
            }
            .alert(
                "Simulator Photo Folder",
                isPresented: Binding(
                    get: { simulatorImportAlertMessage != nil },
                    set: { if !$0 { simulatorImportAlertMessage = nil } }
                )
            ) {
                Button("OK", role: .cancel) { simulatorImportAlertMessage = nil }
            } message: {
                Text(simulatorImportAlertMessage ?? "")
            }
        }
    }

    #if targetEnvironment(simulator)
    private func loadSimulatorMacTestPhotos() {
        isProcessingPhotos = true
        Task {
            let allowedExts: Set<String> = ["jpg", "jpeg", "png", "heic", "heif", "webp"]
            let docsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            let candidateDirs: [URL] = [
                URL(fileURLWithPath: "/tmp/MarineIDPhotos", isDirectory: true),
                docsURL?.appendingPathComponent("ImportedPhotos", isDirectory: true),
                URL(fileURLWithPath: "/Users/kevinhe/Downloads/MarineID", isDirectory: true),
            ].compactMap { $0 }

            let payloads: [Data] = await Task.detached(priority: .userInitiated) {
                var collected: [Data] = []
                for dirURL in candidateDirs {
                    guard let files = try? FileManager.default.contentsOfDirectory(
                        at: dirURL,
                        includingPropertiesForKeys: nil,
                        options: [.skipsHiddenFiles]
                    ) else { continue }
                    for fileURL in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                        if allowedExts.contains(fileURL.pathExtension.lowercased()),
                           let data = try? Data(contentsOf: fileURL),
                           UIImage(data: data) != nil {
                            collected.append(data)
                            if collected.count >= 20 { break }
                        }
                    }
                    if !collected.isEmpty { break }
                }
                return collected
            }.value

            if payloads.isEmpty {
                await MainActor.run {
                    isProcessingPhotos = false
                    simulatorImportAlertMessage =
                        "No readable photos found.\n\nRun in Mac Terminal:\nmkdir -p /tmp/MarineIDPhotos && cp ~/Downloads/MarineID/* /tmp/MarineIDPhotos/\n\nThen tap \"Load Test Photos\" again."
                }
                return
            }
            await handleImportedPhotoPayloads(payloads)
        }
    }
    #endif

    private func handleImportedPhotoPayloads(_ loadedPayloads: [Data]) async {
        await MainActor.run { isProcessingPhotos = true }
        if loadedPayloads.count == 1, let singleData = loadedPayloads.first,
           let uiImage = UIImage(data: singleData) {
            let exif = EXIFExtractor.extractMetadata(from: singleData)
            await MainActor.run {
                capturedPhotoEXIF = exif
                cameraController.capturedImage = uiImage
                classifier.scanImage(uiImage) { scanResult in
                    isProcessingPhotos = false
                    openDetailSheetIfRecognized(for: scanResult, exifMetadata: exif)
                }
            }
        } else if loadedPayloads.count > 1 {
            let engine = classifier.scanEngine
            let batchItems = await Task.detached(priority: .userInitiated) {
                DiveRollScanCoordinator.processBatch(
                    photoDataItems: loadedPayloads,
                    catalog: catalog,
                    scanEngine: engine
                )
            }.value
            await MainActor.run {
                isProcessingPhotos = false
                activeDiveRollBatch = DiveRollBatchPresentation(items: batchItems)
            }
        } else {
            await MainActor.run { isProcessingPhotos = false }
        }
    }

    private func openDetailSheetIfRecognized(for scan: ScanResult, exifMetadata: PhotoEXIFMetadata? = nil) {
        let resolvedEXIF = exifMetadata ?? capturedPhotoEXIF
        switch scan.outcome {
        case .speciesMatch(let top, _):
            activeSheetSelection = ScanSheetSelection(
                taxon: top.taxon,
                prediction: top.asSpeciesPrediction,
                scanResult: scan,
                exifMetadata: resolvedEXIF
            )
        case .higherRankFallback(let rankTaxon, let aggregatedConfidence, _):
            activeSheetSelection = ScanSheetSelection(
                taxon: rankTaxon,
                prediction: SpeciesPrediction(species: rankTaxon, confidence: aggregatedConfidence, rank: 1),
                scanResult: scan,
                exifMetadata: resolvedEXIF
            )
        case .unrecognized:
            // Block one-tap verified species logging when no marine organism is recognized
            break
        }
    }

    // MARK: - Viewfinder Layer

    @ViewBuilder
    private var viewfinderLayer: some View {
        if cameraController.isUsingSimulatorMode || cameraController.capturedImage != nil {
            ZStack {
                LinearGradient(
                    colors: [
                        Color(red: 0.02, green: 0.14, blue: 0.26),
                        Color(red: 0.01, green: 0.25, blue: 0.38),
                        Color(red: 0.01, green: 0.08, blue: 0.16)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )

                if let currentImg = cameraController.capturedImage {
                    VStack(spacing: 12) {
                        SubjectMaskPhotoView(
                            image: currentImg,
                            subjectMask: classifier.activeSubjectMask
                        ) { prompt in
                            cameraController.reSegmentCapturedPhoto(prompt: prompt)
                        }
                        .frame(maxWidth: 280)
                        .shadow(color: .black.opacity(0.45), radius: 16, y: 8)

                        if cameraController.isUsingSimulatorMode,
                           let scenario = cameraController.activeSimulatorScenario {
                            Text("Simulated Underwater Feed: \(scenario.title)")
                                .font(.caption.weight(.medium))
                                .foregroundColor(.cyan.opacity(0.9))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 5)
                                .background(.ultraThinMaterial, in: Capsule())
                        } else if !cameraController.isUsingSimulatorMode {
                            Button {
                                cameraController.capturedImage = nil
                                capturedPhotoEXIF = nil
                            } label: {
                                Label("Return to Live Camera", systemImage: "camera.viewfinder")
                                    .font(.caption.weight(.semibold))
                                    .foregroundColor(.white)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .background(.ultraThinMaterial, in: Capsule())
                            }
                        }
                    }
                    .offset(y: -24)
                }
            }
        } else {
            CameraPreviewLayerView(session: cameraController.session)
        }
    }

    // MARK: - Top Status Header

    private var topStatusHeader: some View {
        HStack(spacing: 10) {
            HStack(spacing: 6) {
                Circle()
                    .fill(classifier.isModelLoaded ? Color.green : Color.orange)
                    .frame(width: 8, height: 8)
                Text("OFFLINE BIOCLIP SCAN")
                    .font(.caption2.weight(.bold))
                    .foregroundColor(.white)
                Text(String(format: "%.1f ms", classifier.lastInferenceTimeMs))
                    .font(.caption2.monospacedDigit())
                    .foregroundColor(.cyan)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(.ultraThinMaterial, in: Capsule())

            Spacer()

            if !cameraController.isUsingSimulatorMode {
                Button {
                    cameraController.toggleTorch()
                } label: {
                    Image(systemName: cameraController.isTorchActive ? "flashlight.on.fill" : "flashlight.off.fill")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundColor(cameraController.isTorchActive ? .yellow : .white)
                        .padding(9)
                        .background(.ultraThinMaterial, in: Circle())
                }
            }
        }
    }

    // MARK: - Simulator Specimen & Three-State Scenario Selector

    private var simulatorSpecimenSelectorStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                #if targetEnvironment(simulator)
                Button {
                    loadSimulatorMacTestPhotos()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "folder.badge.plus")
                            .font(.caption2.weight(.bold))
                            .foregroundColor(.green)
                        Text("Load Test Photos")
                            .font(.caption.weight(.semibold))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 6)
                    .background(Color.green.opacity(0.25), in: Capsule())
                    .overlay(Capsule().stroke(Color.green.opacity(0.75), lineWidth: 1))
                    .foregroundColor(.white)
                }
                #endif

                scenarioPill(
                    scenario: .multiSpeciesReef,
                    tint: .cyan,
                    icon: "hand.tap.fill"
                )
                // Preset buttons for HigherRankFallback & Unrecognized verification
                scenarioPill(
                    scenario: .murkyGenusFallback,
                    tint: .teal,
                    icon: "square.stack.3d.up.fill"
                )
                scenarioPill(
                    scenario: .negativeAnchor(.gear),
                    tint: .orange,
                    icon: "eye.slash.fill"
                )

                ForEach(catalog.allSpecies) { sp in
                    let scenario = SimulatorScanScenario.species(sp)
                    let isSelected = cameraController.activeSimulatorScenario == scenario
                    Button {
                        cameraController.selectSimulatorSpecimen(sp)
                    } label: {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(sp.primaryColor)
                                .frame(width: 10, height: 10)
                            Text(sp.commonName)
                                .font(.caption.weight(.semibold))
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 11)
                        .padding(.vertical, 6)
                        .background(
                            isSelected ? Color.cyan.opacity(0.35) : Color.black.opacity(0.45),
                            in: Capsule()
                        )
                        .overlay(
                            Capsule()
                                .stroke(isSelected ? Color.cyan : Color.white.opacity(0.2), lineWidth: 1)
                        )
                        .foregroundColor(.white)
                    }
                }
            }
            .padding(.vertical, 2)
        }
    }

    private func scenarioPill(scenario: SimulatorScanScenario, tint: Color, icon: String) -> some View {
        let isSelected = cameraController.activeSimulatorScenario == scenario
        return Button {
            cameraController.selectSimulatorScenario(scenario)
        } label: {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.caption2.weight(.bold))
                    .foregroundColor(tint)
                Text(scenario.title)
                    .font(.caption.weight(.semibold))
                    .lineLimit(1)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 6)
            .background(
                isSelected ? tint.opacity(0.35) : Color.black.opacity(0.45),
                in: Capsule()
            )
            .overlay(
                Capsule()
                    .stroke(isSelected ? tint : Color.white.opacity(0.2), lineWidth: 1)
            )
            .foregroundColor(.white)
        }
    }

    // MARK: - Three-State Scan HUD Card

    @ViewBuilder
    private func threeStateScanCard(for scan: ScanResult) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            switch scan.outcome {
            case .speciesMatch(let top, let alternatives):
                speciesMatchContent(top: top, alternatives: alternatives, scan: scan)
            case .higherRankFallback(let rankTaxon, let aggregatedConfidence, let members):
                higherRankFallbackContent(
                    rankTaxon: rankTaxon,
                    aggregatedConfidence: aggregatedConfidence,
                    members: members,
                    scan: scan
                )
            case .unrecognized(let reason):
                unrecognizedContent(reason: reason, scan: scan)
            }
        }
        .padding(14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .stroke(borderColor(for: scan.outcome), lineWidth: 1.2)
        )
    }

    private func borderColor(for outcome: ScanOutcome) -> Color {
        switch outcome {
        case .speciesMatch:
            return Color.cyan.opacity(0.45)
        case .higherRankFallback:
            return Color.yellow.opacity(0.55)
        case .unrecognized:
            return Color.orange.opacity(0.65)
        }
    }

    private func speciesMatchContent(
        top: TaxonCandidate,
        alternatives: [TaxonCandidate],
        scan: ScanResult
    ) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                activeSheetSelection = ScanSheetSelection(
                    taxon: top.taxon,
                    prediction: top.asSpeciesPrediction,
                    scanResult: scan,
                    exifMetadata: capturedPhotoEXIF
                )
            } label: {
                HStack(spacing: 14) {
                    ZStack {
                        Circle()
                            .fill(
                                LinearGradient(
                                    colors: [top.taxon.primaryColor, top.taxon.secondaryColor],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                            .frame(width: 52, height: 52)
                        Image(systemName: top.taxon.heroSymbol)
                            .font(.title3.weight(.bold))
                            .foregroundColor(.white)
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text("MATCH")
                                .font(.caption2.weight(.heavy))
                                .foregroundColor(.cyan)
                                .fixedSize()
                            Text("• \(top.taxon.category.uppercased())")
                                .font(.caption2.weight(.semibold))
                                .foregroundColor(.white.opacity(0.7))
                                .lineLimit(1)
                                .minimumScaleFactor(0.75)
                            if top.taxon.hazardLevel != .harmless {
                                Label(top.taxon.hazardLevel.rawValue, systemImage: top.taxon.hazardLevel.iconName)
                                    .font(.caption2.weight(.bold))
                                    .foregroundColor(top.taxon.hazardLevel.color)
                                    .lineLimit(1)
                                    .fixedSize()
                            }
                        }

                        Text(top.taxon.commonName)
                            .font(.headline.weight(.bold))
                            .foregroundColor(.white)
                            .lineLimit(1)
                            .minimumScaleFactor(0.75)

                        Text(top.taxon.chineseName)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(.white.opacity(0.9))
                            .lineLimit(1)

                        Text(top.taxon.scientificName)
                            .font(.caption)
                            .italic()
                            .foregroundColor(.white.opacity(0.7))
                            .lineLimit(1)
                    }

                    Spacer()

                    VStack(alignment: .trailing, spacing: 4) {
                        Text(top.confidencePercentage)
                            .font(.subheadline.weight(.heavy).monospacedDigit())
                            .foregroundColor(.cyan)
                        Image(systemName: "chevron.up.circle.fill")
                            .font(.title3)
                            .foregroundColor(.white.opacity(0.85))
                    }
                }
            }
            .buttonStyle(.plain)

            if !alternatives.isEmpty {
                Divider().background(Color.white.opacity(0.2))
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(alternatives.prefix(3)) { alt in
                            Button {
                                activeSheetSelection = ScanSheetSelection(
                                    taxon: alt.taxon,
                                    prediction: alt.asSpeciesPrediction,
                                    scanResult: scan,
                                    identificationSource: .candidateSelected,
                                    exifMetadata: capturedPhotoEXIF
                                )
                            } label: {
                                HStack(spacing: 5) {
                                    Text(alt.taxon.commonName)
                                        .font(.caption2.weight(.medium))
                                        .foregroundColor(.white)
                                    Text(alt.confidencePercentage)
                                        .font(.caption2.monospacedDigit())
                                        .foregroundColor(.cyan)
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Color.white.opacity(0.12), in: Capsule())
                            }
                        }
                    }
                }
            }
        }
    }

    private func higherRankFallbackContent(
        rankTaxon: Taxon,
        aggregatedConfidence: Double,
        members: [TaxonCandidate],
        scan: ScanResult
    ) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                activeSheetSelection = ScanSheetSelection(
                    taxon: rankTaxon,
                    prediction: SpeciesPrediction(species: rankTaxon, confidence: aggregatedConfidence, rank: 1),
                    scanResult: scan,
                    exifMetadata: capturedPhotoEXIF
                )
            } label: {
                HStack(spacing: 14) {
                    ZStack {
                        Circle()
                            .fill(
                                LinearGradient(
                                    colors: [Color.yellow.opacity(0.85), Color.teal],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                            .frame(width: 52, height: 52)
                        Image(systemName: "point.3.connected.trianglepath.dotted")
                            .font(.title3.weight(.bold))
                            .foregroundColor(.white)
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text("HIGHER-RANK FALLBACK • \(rankTaxon.rank.displayName.uppercased())")
                                .font(.caption2.weight(.heavy))
                                .foregroundColor(.yellow)
                        }

                        Text(rankTaxon.commonName)
                            .font(.headline.weight(.bold))
                            .foregroundColor(.white)
                            .lineLimit(1)

                        Text(rankTaxon.chineseName)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(.white.opacity(0.9))
                            .lineLimit(1)

                        Text(rankTaxon.scientificName)
                            .font(.caption)
                            .italic()
                            .foregroundColor(.white.opacity(0.7))
                            .lineLimit(1)

                        Text("Species <60%; aggregated across \(members.count) matching \(rankTaxon.rank.displayName.lowercased()) candidates")
                            .font(.caption2)
                            .foregroundColor(.white.opacity(0.72))
                            .lineLimit(1)
                    }

                    Spacer()

                    VStack(alignment: .trailing, spacing: 4) {
                        Text(String(format: "%.1f%%", aggregatedConfidence * 100.0))
                            .font(.subheadline.weight(.heavy).monospacedDigit())
                            .foregroundColor(.yellow)
                        Image(systemName: "chevron.up.circle.fill")
                            .font(.title3)
                            .foregroundColor(.white.opacity(0.85))
                    }
                }
            }
            .buttonStyle(.plain)

            if !members.isEmpty {
                Divider().background(Color.white.opacity(0.2))
                VStack(alignment: .leading, spacing: 6) {
                    Text("Contributing Species Candidates:")
                        .font(.caption2.weight(.semibold))
                        .foregroundColor(.white.opacity(0.75))
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(members) { member in
                                Button {
                                    activeSheetSelection = ScanSheetSelection(
                                        taxon: member.taxon,
                                        prediction: member.asSpeciesPrediction,
                                        scanResult: scan,
                                        identificationSource: .candidateSelected,
                                        exifMetadata: capturedPhotoEXIF
                                    )
                                } label: {
                                    HStack(spacing: 5) {
                                        Text(member.taxon.commonName)
                                            .font(.caption2.weight(.medium))
                                            .foregroundColor(.white)
                                        Text(member.confidencePercentage)
                                            .font(.caption2.monospacedDigit())
                                            .foregroundColor(.yellow)
                                    }
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 4)
                                    .background(Color.white.opacity(0.14), in: Capsule())
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func unrecognizedContent(reason: UnrecognizedReason, scan: ScanResult) -> some View {
        HStack(alignment: .top, spacing: 14) {
            ZStack {
                Circle()
                    .fill(Color.orange.opacity(0.28))
                    .frame(width: 48, height: 48)
                Image(systemName: "eye.slash.fill")
                    .font(.title3.weight(.bold))
                    .foregroundColor(.orange)
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text("UNRECOGNIZED • LOGGING BLOCKED")
                        .font(.caption2.weight(.heavy))
                        .foregroundColor(.orange)
                    if let negId = scan.leadingNegativeAnchorId,
                       let anchor = NegativeBackgroundAnchor(rawValue: negId) {
                        Text("• \(anchor.shortLabel.uppercased())")
                            .font(.caption2.weight(.semibold))
                            .foregroundColor(.white.opacity(0.7))
                    }
                }

                Text("No Marine Organism Recognized")
                    .font(.subheadline.weight(.bold))
                    .foregroundColor(.white)
                Text("未识别到海洋生物")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.white.opacity(0.85))

                Text(reason.userMessage)
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.82))
                    .fixedSize(horizontal: false, vertical: true)

                if let fallbackTaxon = catalog.allSpecies.first {
                    Button {
                        activeSheetSelection = ScanSheetSelection(
                            taxon: fallbackTaxon,
                            prediction: nil,
                            scanResult: scan,
                            identificationSource: .manualOverride,
                            exifMetadata: capturedPhotoEXIF,
                            openManualOverrideOnAppear: true
                        )
                    } label: {
                        Label("Manual Field Guide Override", systemImage: "magnifyingglass")
                            .font(.caption.weight(.bold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Color.orange.opacity(0.25), in: Capsule())
                            .foregroundColor(.orange)
                    }
                    .padding(.top, 2)
                }
            }

            Spacer(minLength: 0)
        }
    }

    // MARK: - Bottom Control Bar

    private var bottomCameraControlBar: some View {
        let isRecognized = classifier.latestScan?.isRecognizedMarineOrganism ?? false

        return HStack(spacing: 18) {
            // Multi-Photo Library Picker (Single Photo -> Subject Mask + EXIF, Multi-Photo -> Dive Roll Scan)
            PhotosPicker(selection: $selectedPhotoItems, maxSelectionCount: 20, matching: .images) {
                VStack(spacing: 4) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.title3.weight(.semibold))
                    Text("Photos")
                        .font(.caption2.weight(.medium))
                }
                .foregroundColor(.white)
                .frame(width: 56, height: 56)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }

            // Files Picker (Direct Mac/iCloud/On-Device File Import)
            Button {
                isShowingFileImporter = true
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: "folder.fill")
                        .font(.title3.weight(.semibold))
                    Text("Files")
                        .font(.caption2.weight(.medium))
                }
                .foregroundColor(.white)
                .frame(width: 56, height: 56)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }

            // Shutter / Identify Capture Button (disabled for one-tap logging when .unrecognized)
            Button {
                capturedPhotoEXIF = nil
                cameraController.captureCurrentFrame { _ in
                    if let latestScan = classifier.latestScan {
                        openDetailSheetIfRecognized(for: latestScan)
                    }
                }
            } label: {
                ZStack {
                    Circle()
                        .strokeBorder(isRecognized ? Color.white : Color.orange.opacity(0.6), lineWidth: 4)
                        .frame(width: 76, height: 76)
                    Circle()
                        .fill(
                            LinearGradient(
                                colors: isRecognized ? [Color.cyan, Color.blue] : [Color.gray.opacity(0.6), Color.black.opacity(0.6)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(width: 62, height: 62)
                    Image(systemName: isRecognized ? "viewfinder" : "xmark.viewfinder")
                        .font(.title2.weight(.bold))
                        .foregroundColor(.white)
                }
            }
            .disabled(!isRecognized && classifier.latestScan != nil)

            // Next Specimen (Simulator) or Pause/Resume Live
            Button {
                if cameraController.isUsingSimulatorMode {
                    cameraController.cycleNextSimulatorSpecimen()
                } else {
                    cameraController.isLiveClassificationPaused.toggle()
                }
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: cameraController.isUsingSimulatorMode ? "arrow.triangle.2.circlepath" : (cameraController.isLiveClassificationPaused ? "play.fill" : "pause.fill"))
                        .font(.title3.weight(.semibold))
                    Text(cameraController.isUsingSimulatorMode ? "Sample" : (cameraController.isLiveClassificationPaused ? "Resume" : "Freeze"))
                        .font(.caption2.weight(.medium))
                }
                .foregroundColor(.white)
                .frame(width: 64, height: 56)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
        }
        .padding(.bottom, 6)
    }
}
