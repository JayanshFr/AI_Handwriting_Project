import Foundation
import Vision
import AppKit
import ImageIO

struct OCRLine: Codable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

struct OCRResponse: Codable {
    let lines: [OCRLine]
    let fullText: String
    let averageConfidence: Float
}

struct ObjectClassification: Codable {
    let label: String
    let confidence: Float
}

struct ObjectDetection: Codable {
    let label: String
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

struct ObjectResponse: Codable {
    let classifications: [ObjectClassification]
    let detections: [ObjectDetection]
    let elapsedMs: Double
}

struct ServeRequest: Codable {
    let mode: String
    let imageBase64: String?
    let path: String?
}

func encodeJSONLine<T: Encodable>(_ value: T, pretty: Bool) -> String? {
    let encoder = JSONEncoder()
    if pretty {
        encoder.outputFormatting = [.prettyPrinted]
    }
    guard let data = try? encoder.encode(value) else { return nil }
    return String(data: data, encoding: .utf8)
}

func topLeftCoords(_ box: CGRect) -> (Double, Double, Double, Double) {
    let topY = 1.0 - box.origin.y - box.size.height
    return (
        max(0.0, Double(box.origin.x)),
        max(0.0, Double(topY)),
        min(1.0, Double(box.size.width)),
        min(1.0, Double(box.size.height))
    )
}

func boxIoU(_ a: ObjectDetection, _ b: ObjectDetection) -> Double {
    let x1 = max(a.x, b.x)
    let y1 = max(a.y, b.y)
    let x2 = min(a.x + a.width, b.x + b.width)
    let y2 = min(a.y + a.height, b.y + b.height)
    let inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    let union = a.width * a.height + b.width * b.height - inter
    return union > 0.0 ? inter / union : 0.0
}

func loadCGImage(fromPath path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(source, 0, nil)
}

func loadCGImage(fromBase64 base64String: String) -> CGImage? {
    let rawBase64: String
    if let commaIdx = base64String.firstIndex(of: ",") {
        rawBase64 = String(base64String[base64String.index(after: commaIdx)...])
    } else {
        rawBase64 = base64String
    }
    guard let data = Data(base64Encoded: rawBase64, options: .ignoreUnknownCharacters),
          let source = CGImageSourceCreateWithData(data as CFData, nil) else {
        return nil
    }
    return CGImageSourceCreateImageAtIndex(source, 0, nil)
}

func detectObjects(in cgImage: CGImage) throws -> ObjectResponse {
    let start = Date()
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    let classifyRequest = VNClassifyImageRequest()
    let animalRequest = VNRecognizeAnimalsRequest()
    let humanRequest = VNDetectHumanRectanglesRequest()
    humanRequest.upperBodyOnly = false
    let faceRequest = VNDetectFaceRectanglesRequest()
    let saliencyRequest = VNGenerateObjectnessBasedSaliencyImageRequest()

    try handler.perform([classifyRequest, animalRequest, humanRequest, faceRequest, saliencyRequest])

    let classifications = (classifyRequest.results ?? [])
        .filter { $0.confidence >= 0.01 }
        .sorted { $0.confidence > $1.confidence }
        .prefix(15)
        .map { ObjectClassification(label: $0.identifier, confidence: $0.confidence) }

    var detections: [ObjectDetection] = []

    for obs in (animalRequest.results ?? []) {
        guard let top = obs.labels.first else { continue }
        let (x, y, w, h) = topLeftCoords(obs.boundingBox)
        detections.append(ObjectDetection(label: top.identifier, confidence: top.confidence, x: x, y: y, width: w, height: h))
    }

    for obs in (humanRequest.results ?? []) {
        let (x, y, w, h) = topLeftCoords(obs.boundingBox)
        detections.append(ObjectDetection(label: "Person", confidence: obs.confidence, x: x, y: y, width: w, height: h))
    }

    for obs in (faceRequest.results ?? []) {
        let (x, y, w, h) = topLeftCoords(obs.boundingBox)
        detections.append(ObjectDetection(label: "Face", confidence: obs.confidence, x: x, y: y, width: w, height: h))
    }

    // Add salient foreground object boxes when not duplicating a localized person/face/animal box.
    let personLabels: Set<String> = ["people", "adult", "child", "teenager", "baby", "portrait", "crowd", "selfie"]
    let primaryObject = classifications.first(where: { !personLabels.contains($0.label) }) ?? classifications.first

    if let topObj = primaryObject, topObj.confidence >= 0.12 {
        for salient in (saliencyRequest.results?.first?.salientObjects ?? []).prefix(2) {
            let (x, y, w, h) = topLeftCoords(salient.boundingBox)
            let candidate = ObjectDetection(
                label: topObj.label,
                confidence: topObj.confidence,
                x: x,
                y: y,
                width: w,
                height: h
            )
            let overlapsExisting = detections.contains { boxIoU($0, candidate) > 0.35 }
            if !overlapsExisting {
                detections.append(candidate)
                break
            }
        }
    }

    let elapsedMs = Date().timeIntervalSince(start) * 1000.0
    return ObjectResponse(
        classifications: Array(classifications),
        detections: detections,
        elapsedMs: elapsedMs
    )
}

func recognizeText(in cgImage: CGImage) throws -> OCRResponse {
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    var recognizedLines: [OCRLine] = []
    var requestError: Error?

    let request = VNRecognizeTextRequest { request, error in
        if let error = error {
            requestError = error
            return
        }
        guard let observations = request.results as? [VNRecognizedTextObservation] else {
            return
        }
        for observation in observations {
            guard let topCandidate = observation.topCandidates(1).first else { continue }
            let (x, y, w, h) = topLeftCoords(observation.boundingBox)
            recognizedLines.append(
                OCRLine(
                    text: topCandidate.string,
                    confidence: topCandidate.confidence,
                    x: x,
                    y: y,
                    width: w,
                    height: h
                )
            )
        }
    }

    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    if #available(macOS 13.0, *) {
        request.automaticallyDetectsLanguage = true
    }

    try handler.perform([request])
    if let requestError = requestError {
        throw requestError
    }

    let fullText = recognizedLines.map { $0.text }.joined(separator: "\n")
    let avgConfidence: Float = recognizedLines.isEmpty
        ? 0.0
        : recognizedLines.reduce(0.0) { $0 + $1.confidence } / Float(recognizedLines.count)

    return OCRResponse(lines: recognizedLines, fullText: fullText, averageConfidence: avgConfidence)
}

let args = CommandLine.arguments
if args.count >= 2 && args[1] == "serve" {
    while let line = readLine(strippingNewline: true) {
        if line.isEmpty { continue }
        guard let data = line.data(using: .utf8),
              let req = try? JSONDecoder().decode(ServeRequest.self, from: data) else {
            print("{\"error\":\"Invalid request JSON\"}")
            fflush(stdout)
            continue
        }

        let cgImage: CGImage?
        if let b64 = req.imageBase64 {
            cgImage = loadCGImage(fromBase64: b64)
        } else if let path = req.path {
            cgImage = loadCGImage(fromPath: path)
        } else {
            cgImage = nil
        }

        guard let image = cgImage else {
            print("{\"error\":\"Failed to decode image\"}")
            fflush(stdout)
            continue
        }

        do {
            if req.mode == "objects" {
                let res = try detectObjects(in: image)
                print(encodeJSONLine(res, pretty: false) ?? "{\"error\":\"Encode failed\"}")
            } else {
                let res = try recognizeText(in: image)
                print(encodeJSONLine(res, pretty: false) ?? "{\"error\":\"Encode failed\"}")
            }
        } catch {
            let msg = error.localizedDescription.replacingOccurrences(of: "\"", with: "'")
            print("{\"error\":\"\(msg)\"}")
        }
        fflush(stdout)
    }
    exit(0)
}

let mode: String
let imagePath: String
if args.count >= 3 && (args[1] == "ocr" || args[1] == "objects") {
    mode = args[1]
    imagePath = args[2]
} else if args.count >= 2 {
    mode = "ocr"
    imagePath = args[1]
} else {
    fputs("Usage: vision_ocr [ocr|objects|serve] <image_path>\n", stderr)
    exit(1)
}

guard let cgImage = loadCGImage(fromPath: imagePath) else {
    fputs("Failed to load image at \(imagePath)\n", stderr)
    exit(2)
}

do {
    if mode == "objects" {
        let res = try detectObjects(in: cgImage)
        print(encodeJSONLine(res, pretty: true) ?? "{}")
    } else {
        let res = try recognizeText(in: cgImage)
        print(encodeJSONLine(res, pretty: true) ?? "{}")
    }
} catch {
    fputs("Vision request failed: \(error.localizedDescription)\n", stderr)
    exit(3)
}
