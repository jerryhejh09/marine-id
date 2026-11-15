import AVFoundation
import PhotosUI
import SwiftUI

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

// MARK: - Main Camera & On-Device Identification View

struct CameraIdentifyView: View {
    @StateObject private var cameraController = CameraSessionController()
    @ObservedObject private var classifier = VisionClassifierService.shared
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var selectedPredictionForSheet: SpeciesPrediction?
    @State private var selectedSpeciesForLogbook: MarineSpecies?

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

                    // Live Top Predictions Card
                    if !classifier.topPredictions.isEmpty {
                        livePredictionsCard
                    }

                    // Bottom Camera Controls
                    bottomCameraControlBar
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
            }
            .navigationBarHidden(true)
            .onAppear {
                cameraController.checkPermissionsAndSetup()
                LocationService.shared.requestCurrentLocation()
            }
            .onChange(of: selectedPhotoItem) { newItem in
                guard let newItem = newItem else { return }
                Task {
                    if let data = try? await newItem.loadTransferable(type: Data.self),
                       let uiImage = UIImage(data: data) {
                        await MainActor.run {
                            cameraController.capturedImage = uiImage
                            classifier.classifyImage(uiImage) { predictions in
                                if let top = predictions.first {
                                    selectedPredictionForSheet = top
                                }
                            }
                        }
                    }
                }
            }
            .sheet(item: $selectedPredictionForSheet) { prediction in
                SpeciesDetailSheetView(
                    species: prediction.species,
                    prediction: prediction,
                    capturedImage: cameraController.capturedImage
                )
            }
        }
    }

    // MARK: - Viewfinder Layer

    @ViewBuilder
    private var viewfinderLayer: some View {
        if cameraController.isUsingSimulatorMode {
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
                    VStack(spacing: 14) {
                        Image(uiImage: currentImg)
                            .resizable()
                            .scaledToFit()
                            .frame(width: 240, height: 240)
                            .clipShape(RoundedRectangle(cornerRadius: 28, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 28, style: .continuous)
                                    .stroke(Color.cyan.opacity(0.6), lineWidth: 2)
                            )
                            .shadow(color: .black.opacity(0.45), radius: 16, y: 8)

                        if let simSpecies = cameraController.activeSimulatorSpecies {
                            Text("Simulated Underwater Feed: \(simSpecies.commonName)")
                                .font(.caption.weight(.medium))
                                .foregroundColor(.cyan.opacity(0.9))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 5)
                                .background(.ultraThinMaterial, in: Capsule())
                        }
                    }
                    .offset(y: -30)
                }

                // Viewfinder Reticle Corners
                RoundedRectangle(cornerRadius: 32, style: .continuous)
                    .strokeBorder(
                        style: StrokeStyle(lineWidth: 2, dash: [18, 14])
                    )
                    .foregroundColor(.white.opacity(0.35))
                    .frame(width: 270, height: 270)
                    .offset(y: -42)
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
                Text("OFFLINE COREML")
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

    // MARK: - Simulator Specimen Selector

    private var simulatorSpecimenSelectorStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(catalog.allSpecies) { sp in
                    let isSelected = cameraController.activeSimulatorSpecies?.id == sp.id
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

    // MARK: - Live Predictions HUD Card

    private var livePredictionsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let primary = classifier.topPredictions.first {
                Button {
                    selectedPredictionForSheet = primary
                } label: {
                    HStack(spacing: 14) {
                        ZStack {
                            Circle()
                                .fill(
                                    LinearGradient(
                                        colors: [primary.species.primaryColor, primary.species.secondaryColor],
                                        startPoint: .topLeading,
                                        endPoint: .bottomTrailing
                                    )
                                )
                                .frame(width: 52, height: 52)
                            Image(systemName: primary.species.heroSymbol)
                                .font(.title3.weight(.bold))
                                .foregroundColor(.white)
                        }

                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text("TOP MATCH")
                                    .font(.caption2.weight(.heavy))
                                    .foregroundColor(.cyan)
                                Text("• \(primary.species.category.uppercased())")
                                    .font(.caption2.weight(.semibold))
                                    .foregroundColor(.white.opacity(0.7))
                                if primary.species.hazardLevel != .harmless {
                                    Label(primary.species.hazardLevel.rawValue, systemImage: primary.species.hazardLevel.iconName)
                                        .font(.caption2.weight(.bold))
                                        .foregroundColor(primary.species.hazardLevel.color)
                                }
                            }

                            Text(primary.species.commonName)
                                .font(.headline.weight(.bold))
                                .foregroundColor(.white)
                                .lineLimit(1)

                            Text("\(primary.species.scientificName) • \(primary.species.chineseName)")
                                .font(.caption)
                                .italic()
                                .foregroundColor(.white.opacity(0.8))
                                .lineLimit(1)
                        }

                        Spacer()

                        VStack(alignment: .trailing, spacing: 4) {
                            Text(primary.confidencePercentage)
                                .font(.subheadline.weight(.heavy).monospacedDigit())
                                .foregroundColor(.cyan)
                            Image(systemName: "chevron.up.circle.fill")
                                .font(.title3)
                                .foregroundColor(.white.opacity(0.85))
                        }
                    }
                }
                .buttonStyle(.plain)

                // Secondary runners-up chips
                if classifier.topPredictions.count > 1 {
                    Divider().background(Color.white.opacity(0.2))
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(classifier.topPredictions.dropFirst().prefix(3)) { alt in
                                Button {
                                    selectedPredictionForSheet = alt
                                } label: {
                                    HStack(spacing: 5) {
                                        Text(alt.species.commonName)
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
        .padding(14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .stroke(Color.white.opacity(0.2), lineWidth: 1)
        )
    }

    // MARK: - Bottom Control Bar

    private var bottomCameraControlBar: some View {
        HStack(spacing: 36) {
            // Photo Library Picker
            PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                VStack(spacing: 4) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.title3.weight(.semibold))
                    Text("Photos")
                        .font(.caption2.weight(.medium))
                }
                .foregroundColor(.white)
                .frame(width: 64, height: 56)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }

            // Shutter / Identify Capture Button
            Button {
                cameraController.captureCurrentFrame { _ in
                    if let top = classifier.topPredictions.first {
                        selectedPredictionForSheet = top
                    }
                }
            } label: {
                ZStack {
                    Circle()
                        .strokeBorder(Color.white, lineWidth: 4)
                        .frame(width: 76, height: 76)
                    Circle()
                        .fill(
                            LinearGradient(
                                colors: [Color.cyan, Color.blue],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(width: 62, height: 62)
                    Image(systemName: "viewfinder")
                        .font(.title2.weight(.bold))
                        .foregroundColor(.white)
                }
            }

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
