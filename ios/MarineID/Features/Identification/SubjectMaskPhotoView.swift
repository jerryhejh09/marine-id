import SwiftUI

struct SubjectMaskPhotoView: View {
    let image: UIImage
    let subjectMask: SubjectMask?
    let onPrompt: (SegmentationPrompt) -> Void

    @State private var dragStart: CGPoint?
    @State private var dragCurrent: CGPoint?

    private var imageAspectRatio: CGFloat {
        let w = max(1.0, image.size.width)
        let h = max(1.0, image.size.height)
        return max(0.3, min(3.0, w / h))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            GeometryReader { geo in
                let canvasSize = geo.size
                ZStack(alignment: .topLeading) {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(width: canvasSize.width, height: canvasSize.height)

                    if let mask = subjectMask {
                        // 15%-padded crop boundary
                        let paddedRect = CGRect(
                            x: mask.paddedCropBox.x * canvasSize.width,
                            y: mask.paddedCropBox.y * canvasSize.height,
                            width: mask.paddedCropBox.width * canvasSize.width,
                            height: mask.paddedCropBox.height * canvasSize.height
                        )
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(
                                style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])
                            )
                            .foregroundColor(.yellow.opacity(0.85))
                            .frame(width: paddedRect.width, height: paddedRect.height)
                            .position(x: paddedRect.midX, y: paddedRect.midY)

                        // Glowing Subject Mask contour polygon
                        if mask.contourPoints.count >= 3 {
                            let contourPath = buildContourPath(points: mask.contourPoints, in: canvasSize)
                            contourPath
                                .fill(Color.cyan.opacity(0.18))
                            contourPath
                                .stroke(Color.cyan, style: StrokeStyle(lineWidth: 3.0, lineJoin: .round))
                                .shadow(color: .cyan, radius: 6)
                            contourPath
                                .stroke(Color.white.opacity(0.9), style: StrokeStyle(lineWidth: 1.2, lineJoin: .round))
                        }

                        // Point prompt indicator reticule
                        if case .point(let pt) = mask.prompt {
                            Circle()
                                .fill(Color.cyan)
                                .frame(width: 12, height: 12)
                                .overlay(Circle().stroke(Color.white, lineWidth: 2))
                                .shadow(color: .black.opacity(0.5), radius: 3)
                                .position(x: pt.x * canvasSize.width, y: pt.y * canvasSize.height)
                        }
                    }

                    // Active drag box preview
                    if let start = dragStart, let current = dragCurrent,
                       hypot(current.x - start.x, current.y - start.y) >= 12 {
                        let box = normalizedDragCGRect(start: start, end: current, in: canvasSize)
                        Rectangle()
                            .fill(Color.cyan.opacity(0.15))
                            .overlay(
                                Rectangle()
                                    .stroke(Color.cyan, style: StrokeStyle(lineWidth: 2, dash: [5, 3]))
                            )
                            .frame(width: box.width, height: box.height)
                            .position(x: box.midX, y: box.midY)
                    }
                }
                .contentShape(Rectangle())
                .highPriorityGesture(
                    DragGesture(minimumDistance: 0, coordinateSpace: .local)
                        .onChanged { value in
                            if dragStart == nil {
                                dragStart = value.startLocation
                            }
                            dragCurrent = value.location
                        }
                        .onEnded { value in
                            defer {
                                dragStart = nil
                                dragCurrent = nil
                            }
                            guard canvasSize.width > 1 && canvasSize.height > 1 else { return }
                            let start = value.startLocation
                            let end = value.location
                            let distance = hypot(end.x - start.x, end.y - start.y)

                            if distance < 12 {
                                let normPoint = NormalizedPoint(
                                    x: end.x / canvasSize.width,
                                    y: end.y / canvasSize.height
                                ).clamped
                                onPrompt(.point(normPoint))
                            } else {
                                let minX = max(0.0, min(1.0, min(start.x, end.x) / canvasSize.width))
                                let minY = max(0.0, min(1.0, min(start.y, end.y) / canvasSize.height))
                                let maxX = max(minX + 0.04, min(1.0, max(start.x, end.x) / canvasSize.width))
                                let maxY = max(minY + 0.04, min(1.0, max(start.y, end.y) / canvasSize.height))
                                let normRect = NormalizedRect(
                                    x: minX,
                                    y: minY,
                                    width: maxX - minX,
                                    height: maxY - minY
                                )
                                onPrompt(.box(normRect))
                            }
                        }
                )
            }
            .aspectRatio(imageAspectRatio, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .stroke(Color.cyan.opacity(0.55), lineWidth: 1.5)
            )

            // Status bar & 15%-padded crop preview
            HStack(spacing: 10) {
                if let mask = subjectMask {
                    Image(uiImage: mask.croppedImage)
                        .resizable()
                        .scaledToFill()
                        .frame(width: 38, height: 38)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .stroke(Color.yellow.opacity(0.8), lineWidth: 1)
                        )

                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(mask.prompt.displayLabel)
                                .font(.caption.weight(.bold))
                                .foregroundColor(.white)
                                .lineLimit(1)
                                .minimumScaleFactor(0.8)
                            if mask.usedCachedImageEncoding {
                                Text("CACHED")
                                    .font(.system(size: 9, weight: .heavy))
                                    .lineLimit(1)
                                    .fixedSize()
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 2)
                                    .background(Color.green.opacity(0.2), in: Capsule())
                                    .foregroundColor(.green)
                            }
                        }
                        Text("Tap any organism or drag a box")
                            .font(.caption2)
                            .foregroundColor(.white.opacity(0.65))
                            .lineLimit(1)
                    }
                } else {
                    Text("Tap an organism or drag a box to segment Subject Mask")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.7))
                }

                Spacer()

                Button {
                    onPrompt(.autoSaliency)
                } label: {
                    Label("Auto", systemImage: "sparkles")
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color.cyan.opacity(0.18), in: Capsule())
                        .foregroundColor(.cyan)
                }
            }
        }
    }

    private func buildContourPath(points: [NormalizedPoint], in size: CGSize) -> Path {
        var path = Path()
        guard let first = points.first else { return path }
        path.move(to: CGPoint(x: first.x * size.width, y: first.y * size.height))
        for pt in points.dropFirst() {
            path.addLine(to: CGPoint(x: pt.x * size.width, y: pt.y * size.height))
        }
        path.closeSubpath()
        return path
    }

    private func normalizedDragCGRect(start: CGPoint, end: CGPoint, in size: CGSize) -> CGRect {
        let x0 = max(0, min(start.x, end.x))
        let y0 = max(0, min(start.y, end.y))
        let x1 = min(size.width, max(start.x, end.x))
        let y1 = min(size.height, max(start.y, end.y))
        return CGRect(x: x0, y: y0, width: max(4, x1 - x0), height: max(4, y1 - y0))
    }
}
