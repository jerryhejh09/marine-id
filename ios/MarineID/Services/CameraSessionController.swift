import AVFoundation
import Foundation
import UIKit

enum SimulatorScanScenario: Identifiable, Hashable {
    case species(Taxon)
    case multiSpeciesReef
    case murkyGenusFallback
    case negativeAnchor(NegativeBackgroundAnchor)

    var id: String {
        switch self {
        case .species(let sp):
            return "sp_\(sp.id)"
        case .multiSpeciesReef:
            return "scenario_multi_species_reef"
        case .murkyGenusFallback:
            return "scenario_murky_genus"
        case .negativeAnchor(let anchor):
            return "scenario_\(anchor.rawValue)"
        }
    }

    var title: String {
        switch self {
        case .species(let sp):
            return sp.commonName
        case .multiSpeciesReef:
            return "Multi-Species Reef (SAM Tap)"
        case .murkyGenusFallback:
            return "Murky Water (Genus Fallback)"
        case .negativeAnchor(let anchor):
            return "Bg: \(anchor.shortLabel)"
        }
    }
}

final class CameraSessionController: NSObject, ObservableObject {
    @Published var isAuthorized: Bool = false
    @Published var isUsingSimulatorMode: Bool = false
    @Published var isTorchActive: Bool = false
    @Published var isLiveClassificationPaused: Bool = false
    @Published var capturedImage: UIImage?
    @Published var activeSimulatorSpecies: MarineSpecies?
    @Published var activeSimulatorScenario: SimulatorScanScenario?

    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.marineid.camera.session")
    private let videoOutputQueue = DispatchQueue(label: "com.marineid.camera.video")
    private let photoOutput = AVCapturePhotoOutput()
    private var photoCaptureCompletion: ((UIImage?) -> Void)?

    override init() {
        super.init()
        let allSpecies = SpeciesCatalogService.shared.allSpecies
        if let first = allSpecies.first {
            activeSimulatorSpecies = first
            activeSimulatorScenario = .species(first)
        }
    }

    func checkPermissionsAndSetup() {
        #if targetEnvironment(simulator)
        DispatchQueue.main.async {
            self.isUsingSimulatorMode = true
            self.isAuthorized = true
            self.runSimulatorSampleInference()
        }
        #else
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            DispatchQueue.main.async { self.isAuthorized = true }
            configureSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async { self?.isAuthorized = granted }
                if granted {
                    self?.configureSession()
                } else {
                    DispatchQueue.main.async {
                        self?.isUsingSimulatorMode = true
                        self?.runSimulatorSampleInference()
                    }
                }
            }
        default:
            DispatchQueue.main.async {
                self.isAuthorized = false
                self.isUsingSimulatorMode = true
                self.runSimulatorSampleInference()
            }
        }
        #endif
    }

    private func configureSession() {
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .photo

            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration()
                DispatchQueue.main.async {
                    self.isUsingSimulatorMode = true
                    self.runSimulatorSampleInference()
                }
                return
            }
            self.session.addInput(input)

            let videoOutput = AVCaptureVideoDataOutput()
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.setSampleBufferDelegate(self, queue: self.videoOutputQueue)
            if self.session.canAddOutput(videoOutput) {
                self.session.addOutput(videoOutput)
            }

            if self.session.canAddOutput(self.photoOutput) {
                self.session.addOutput(self.photoOutput)
            }

            self.session.commitConfiguration()
            self.session.startRunning()
        }
    }

    func selectSimulatorSpecimen(_ species: MarineSpecies) {
        activeSimulatorSpecies = species
        activeSimulatorScenario = .species(species)
        runSimulatorSampleInference()
    }

    func selectSimulatorScenario(_ scenario: SimulatorScanScenario) {
        activeSimulatorScenario = scenario
        if case .species(let sp) = scenario {
            activeSimulatorSpecies = sp
        }
        runSimulatorSampleInference()
    }

    func cycleNextSimulatorSpecimen() {
        let list = SpeciesCatalogService.shared.allSpecies
        guard !list.isEmpty else { return }
        if let current = activeSimulatorSpecies,
           let idx = list.firstIndex(of: current) {
            let nextIdx = (idx + 1) % list.count
            let nextSpecies = list[nextIdx]
            activeSimulatorSpecies = nextSpecies
            activeSimulatorScenario = .species(nextSpecies)
        } else if let first = list.first {
            activeSimulatorSpecies = first
            activeSimulatorScenario = .species(first)
        }
        runSimulatorSampleInference()
    }

    func runSimulatorSampleInference(completion: ((UIImage?) -> Void)? = nil) {
        switch activeSimulatorScenario {
        case .multiSpeciesReef:
            let reefImg = SpeciesCatalogService.shared.renderMultiSpeciesReefSampleImage()
            capturedImage = reefImg
            VisionClassifierService.shared.segmentAndScanImage(reefImg, prompt: .autoSaliency) { _, _ in
                completion?(reefImg)
            }
        case .murkyGenusFallback:
            if let ocellaris = SpeciesCatalogService.shared.taxon(forId: "amphiprion_ocellaris") {
                capturedImage = SpeciesCatalogService.shared.renderSpecimenSampleImage(for: ocellaris)
            }
            let image = capturedImage
            VisionClassifierService.shared.evaluateSimulatedProbabilities([
                "amphiprion_ocellaris": 0.34,
                "amphiprion_percula": 0.14,
                "amphiprion_clarkii": 0.08,
                "chelonia_mydas": 0.22
            ]) { _ in
                completion?(image)
            }
        case .negativeAnchor(let anchor):
            let negImg = SpeciesCatalogService.shared.renderNegativeAnchorSampleImage(for: anchor)
            capturedImage = negImg
            VisionClassifierService.shared.evaluateSimulatedProbabilities([
                anchor.rawValue: 0.62,
                "amphiprion_ocellaris": 0.18,
                "chelonia_mydas": 0.12
            ]) { _ in
                completion?(negImg)
            }
        case .species(let species):
            let sampleImg = SpeciesCatalogService.shared.renderSpecimenSampleImage(for: species)
            capturedImage = sampleImg
            VisionClassifierService.shared.scanImage(sampleImg) { _ in
                completion?(sampleImg)
            }
        case .none:
            guard let species = activeSimulatorSpecies else {
                completion?(nil)
                return
            }
            let sampleImg = SpeciesCatalogService.shared.renderSpecimenSampleImage(for: species)
            capturedImage = sampleImg
            VisionClassifierService.shared.scanImage(sampleImg) { _ in
                completion?(sampleImg)
            }
        }
    }

    func reSegmentCapturedPhoto(prompt: SegmentationPrompt, completion: ((SubjectMask?, ScanResult) -> Void)? = nil) {
        guard let currentImage = capturedImage else { return }
        VisionClassifierService.shared.segmentAndScanImage(currentImage, prompt: prompt, completion: completion)
    }

    func captureCurrentFrame(completion: @escaping (UIImage?) -> Void) {
        if isUsingSimulatorMode {
            runSimulatorSampleInference(completion: completion)
            return
        }

        photoCaptureCompletion = completion
        let settings = AVCapturePhotoSettings()
        photoOutput.capturePhoto(with: settings, delegate: self)
    }

    func toggleTorch() {
        guard let device = AVCaptureDevice.default(for: .video), device.hasTorch else { return }
        do {
            try device.lockForConfiguration()
            device.torchMode = device.isTorchActive ? .off : .on
            let active = device.isTorchActive
            device.unlockForConfiguration()
            DispatchQueue.main.async { self.isTorchActive = active }
        } catch {
            print("[CameraSessionController] Torch error: \(error)")
        }
    }
}

extension CameraSessionController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard !isLiveClassificationPaused,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        VisionClassifierService.shared.classifyLiveFrame(pixelBuffer: pixelBuffer, orientation: .right)
    }
}

extension CameraSessionController: AVCapturePhotoCaptureDelegate {
    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        guard error == nil,
              let data = photo.fileDataRepresentation(),
              let image = UIImage(data: data) else {
            DispatchQueue.main.async { self.photoCaptureCompletion?(nil) }
            return
        }

        DispatchQueue.main.async {
            self.capturedImage = image
            VisionClassifierService.shared.scanImage(image) { _ in
                self.photoCaptureCompletion?(image)
            }
        }
    }
}
