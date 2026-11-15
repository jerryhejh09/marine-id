import AVFoundation
import Foundation
import UIKit

final class CameraSessionController: NSObject, ObservableObject {
    @Published var isAuthorized: Bool = false
    @Published var isUsingSimulatorMode: Bool = false
    @Published var isTorchActive: Bool = false
    @Published var isLiveClassificationPaused: Bool = false
    @Published var capturedImage: UIImage?
    @Published var activeSimulatorSpecies: MarineSpecies?

    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.marineid.camera.session")
    private let videoOutputQueue = DispatchQueue(label: "com.marineid.camera.video")
    private let photoOutput = AVCapturePhotoOutput()
    private var photoCaptureCompletion: ((UIImage?) -> Void)?

    override init() {
        super.init()
        let allSpecies = SpeciesCatalogService.shared.allSpecies
        activeSimulatorSpecies = allSpecies.first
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
        runSimulatorSampleInference()
    }

    func cycleNextSimulatorSpecimen() {
        let list = SpeciesCatalogService.shared.allSpecies
        guard !list.isEmpty else { return }
        if let current = activeSimulatorSpecies,
           let idx = list.firstIndex(of: current) {
            let nextIdx = (idx + 1) % list.count
            activeSimulatorSpecies = list[nextIdx]
        } else {
            activeSimulatorSpecies = list.first
        }
        runSimulatorSampleInference()
    }

    func runSimulatorSampleInference() {
        guard let species = activeSimulatorSpecies else { return }
        let sampleImg = SpeciesCatalogService.shared.renderSpecimenSampleImage(for: species)
        capturedImage = sampleImg
        VisionClassifierService.shared.classifyImage(sampleImg)
    }

    func captureCurrentFrame(completion: @escaping (UIImage?) -> Void) {
        if isUsingSimulatorMode {
            if let species = activeSimulatorSpecies {
                let image = SpeciesCatalogService.shared.renderSpecimenSampleImage(for: species)
                capturedImage = image
                VisionClassifierService.shared.classifyImage(image) { _ in
                    completion(image)
                }
            } else {
                completion(nil)
            }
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
            VisionClassifierService.shared.classifyImage(image) { _ in
                self.photoCaptureCompletion?(image)
            }
        }
    }
}
