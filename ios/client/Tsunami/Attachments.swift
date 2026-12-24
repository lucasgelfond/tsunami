import PDFKit
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import Vision

/// Something added to a message: a file's text, or a picture with the text read off it.
struct Attachment: Identifiable, Codable, Hashable {
    let id: UUID
    let name: String
    /// A file's text, or the text found in a picture ("" when there is none).
    let text: String
    /// A picture's JPEG in Documents/Attachments.
    let imageFile: String?

    var isImage: Bool { imageFile != nil }
    var imageURL: URL? { imageFile.map { Self.folder.appendingPathComponent($0) } }

    static var folder: URL {
        let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!.appendingPathComponent("Attachments")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    /// How the model reads it when it cannot see pictures.
    var asText: String {
        isImage
            ? "[Picture \(name)\(text.isEmpty ? ": no text in it" : ", the text in it")]\n\(text)"
            : "[File \(name)]\n\(text)"
    }
}

enum AttachmentReader {
    struct Failure: LocalizedError { let errorDescription: String? }

    /// About 6K tokens: more than that takes minutes to read on a phone.
    private static let most = 24_000

    static func picture(_ image: UIImage, name: String) async throws -> Attachment {
        let id = UUID()
        let file = "\(id.uuidString).jpg"
        let small = image.preparingThumbnail(of: fit(image.size, within: 1024)) ?? image
        guard let jpeg = small.jpegData(compressionQuality: 0.85) else { throw Failure(errorDescription: "That picture couldn’t be read.") }
        try jpeg.write(to: Attachment.folder.appendingPathComponent(file))
        // Read the text at full size: small print is gone from the thumbnail.
        let text = (try? await recognizeText(in: image)) ?? ""
        return Attachment(id: id, name: name, text: String(text.prefix(most)), imageFile: file)
    }

    private static func fit(_ size: CGSize, within side: CGFloat) -> CGSize {
        let scale = min(1, side / max(size.width, size.height, 1))
        return CGSize(width: size.width * scale, height: size.height * scale)
    }

    private static func recognizeText(in image: UIImage) async throws -> String {
        guard let cg = image.cgImage else { return "" }
        let orientation = CGImagePropertyOrientation(image.imageOrientation)
        return try await Task.detached(priority: .userInitiated) {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = true
            try VNImageRequestHandler(cgImage: cg, orientation: orientation).perform([request])
            return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
        }.value
    }

    static func file(_ url: URL) async throws -> Attachment {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let name = url.lastPathComponent
        let type = UTType(filenameExtension: url.pathExtension)
        if type?.conforms(to: .image) == true {
            guard let image = UIImage(data: try Data(contentsOf: url)) else { throw Failure(errorDescription: "\(name) couldn’t be opened.") }
            return try await picture(image, name: name)
        }
        let text: String
        if type?.conforms(to: .pdf) == true {
            guard let pdf = PDFDocument(url: url) else { throw Failure(errorDescription: "\(name) couldn’t be opened.") }
            text = pdf.string ?? ""
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw Failure(errorDescription: "\(name) has no text in it, only scanned pages.")
            }
        } else {
            let data = try Data(contentsOf: url)
            guard let read = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .utf16) else {
                throw Failure(errorDescription: "\(name) isn’t a text file.")
            }
            text = read
        }
        let cut = text.count > most ? String(text.prefix(most)) + "\n[The rest of the file is left out.]" : text
        return Attachment(id: UUID(), name: name, text: cut, imageFile: nil)
    }
}

private extension CGImagePropertyOrientation {
    init(_ o: UIImage.Orientation) {
        switch o {
        case .up: self = .up
        case .upMirrored: self = .upMirrored
        case .down: self = .down
        case .downMirrored: self = .downMirrored
        case .left: self = .left
        case .leftMirrored: self = .leftMirrored
        case .right: self = .right
        case .rightMirrored: self = .rightMirrored
        @unknown default: self = .up
        }
    }
}

/// The sheet behind the composer's plus.
struct AttachSheet: View {
    enum Source { case camera, photos, files }
    var pick: (Source) -> Void
    var openTools: () -> Void
    var close: () -> Void

    var body: some View {
        VStack(spacing: 12) {
            SheetHeader(title: "Add to chat", glyph: .close, label: "Close", action: close)
            HStack(spacing: 10) {
                tile("Camera", .camera) { pick(.camera) }
                    .disabled(!UIImagePickerController.isSourceTypeAvailable(.camera))
                tile("Photos", .photo) { pick(.photos) }
                tile("Files", .file) { pick(.files) }
            }
            Button(action: openTools) {
                HStack {
                    Text("Tools").scaled(18, .medium).foregroundStyle(Theme.text)
                    Spacer()
                    GlyphIcon(.forward, size: 18).foregroundStyle(Theme.muted)
                }
                .padding(.horizontal, 20)
                .frame(height: 62)
                .background(Theme.sheetCard, in: RoundedRectangle(cornerRadius: 26))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
    }

    private func tile(_ title: String, _ glyph: Glyph, action: @escaping () -> Void) -> some View {
        Button {
            close()
            action()
        } label: {
            VStack(spacing: 10) {
                GlyphIcon(glyph, size: 28)
                Text(title).scaled(15, .medium).frame(height: 20)
            }
            .foregroundStyle(Theme.text)
            .frame(maxWidth: .infinity)
            .frame(height: 104)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 22))
        }
        .buttonStyle(.plain)
    }
}

/// The system camera.
struct CameraPicker: UIViewControllerRepresentable {
    var onImage: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ picker: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(self) }

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: CameraPicker
        init(_ parent: CameraPicker) { self.parent = parent }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let image = info[.originalImage] as? UIImage { parent.onImage(image) }
            parent.dismiss()
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { parent.dismiss() }
    }
}

/// An attachment in the composer or on a sent message.
struct AttachmentChip: View {
    let attachment: Attachment
    /// The model reads only the picture's text.
    let textOnly: Bool
    var onRemove: (() -> Void)? = nil

    private var detail: String? {
        guard attachment.isImage, textOnly else { return nil }
        return attachment.text.isEmpty ? "No text found. This model can’t see pictures." : "Text only"
    }

    var body: some View {
        HStack(spacing: 8) {
            if let url = attachment.imageURL, let image = UIImage(contentsOfFile: url.path) {
                Image(uiImage: image).resizable().scaledToFill().frame(width: 36, height: 36).clipShape(RoundedRectangle(cornerRadius: 8))
            } else {
                Image(systemName: "doc.text").scaled(18).frame(width: 28, height: 36)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(attachment.name).scaled(14, .medium).lineLimit(1)
                if let detail { Text(detail).scaled(12).foregroundStyle(Theme.muted) }
            }
            if let onRemove {
                Button(action: onRemove) {
                    Image(systemName: "xmark").scaled(12, .semibold).foregroundStyle(Theme.muted).frame(width: 32, height: 36)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Remove \(attachment.name)")
            }
        }
        .foregroundStyle(Theme.text)
        .padding(.leading, 6)
        .padding(.trailing, onRemove == nil ? 12 : 2)
        .padding(.vertical, 4)
        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 14))
        .frame(maxWidth: 300, alignment: .leading)
    }
}
