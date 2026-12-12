import Foundation
import Metal
import MetalFX

// Build:
// swiftc -O -framework Metal -framework MetalFX -framework Foundation main.swift -o metalfx_upscaler

// MARK: - Errors

struct UpscalerError: Error, CustomStringConvertible, LocalizedError {
    let description: String

    init(_ message: String) {
        description = message
    }

    var errorDescription: String? {
        description
    }
}

// MARK: - Command-line arguments

enum ScalingMode: String {
    case temporal
    case spatial
}

struct Options {
    let manifestURL: URL
    let outputDirectory: URL
    let mode: ScalingMode

    static let usage = """
    Usage: metalfx_upscaler --manifest <aov_manifest.json> --out-dir <dir> [--mode temporal|spatial]
           metalfx_upscaler --probe

      --manifest   Input AOV manifest
      --out-dir    Output directory
      --mode       Scaling mode (default: temporal)
      --probe      Check MetalFX unified-memory GPU support and exit 0 if ready
      --help       Show this help
    """

    static func parse(_ arguments: [String]) throws -> Options {
        var manifestPath: String?
        var outputPath: String?
        var selectedMode: ScalingMode?

        var index = 0

        while index < arguments.count {
            let flag = arguments[index]

            guard flag == "--manifest" ||
                  flag == "--out-dir" ||
                  flag == "--mode" else {
                throw UpscalerError("Unknown argument '\(flag)'.\n\(usage)")
            }

            guard index + 1 < arguments.count else {
                throw UpscalerError("Missing value for \(flag).\n\(usage)")
            }

            let value = arguments[index + 1]

            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw UpscalerError("Invalid value for \(flag).\n\(usage)")
            }

            switch flag {
            case "--manifest":
                guard manifestPath == nil else {
                    throw UpscalerError("Duplicate --manifest argument.")
                }
                manifestPath = value

            case "--out-dir":
                guard outputPath == nil else {
                    throw UpscalerError("Duplicate --out-dir argument.")
                }
                outputPath = value

            case "--mode":
                guard selectedMode == nil else {
                    throw UpscalerError("Duplicate --mode argument.")
                }

                guard let mode = ScalingMode(rawValue: value) else {
                    throw UpscalerError(
                        "Invalid mode '\(value)'. Expected temporal or spatial."
                    )
                }

                selectedMode = mode

            default:
                throw UpscalerError("Unexpected argument '\(flag)'.")
            }

            index += 2
        }

        guard let manifestPath = manifestPath,
              let outputPath = outputPath else {
            throw UpscalerError(usage)
        }

        return Options(
            manifestURL: URL(
                fileURLWithPath: manifestPath,
                isDirectory: false
            ).standardizedFileURL,
            outputDirectory: URL(
                fileURLWithPath: outputPath,
                isDirectory: true
            ).standardizedFileURL,
            mode: selectedMode ?? .temporal
        )
    }
}

// MARK: - Manifest models

struct InputFrame: Decodable {
    let frame: Int
    let color: String
    let depth: String
    let motion: String
    let jitterX: Float
    let jitterY: Float

    enum CodingKeys: String, CodingKey {
        case frame
        case color
        case depth
        case motion
        case jitterX = "jitter_x"
        case jitterY = "jitter_y"
    }
}

struct InputManifest: Decodable {
    let renderWidth: Int
    let renderHeight: Int
    let targetWidth: Int
    let targetHeight: Int
    let clipStart: Float
    let frames: [InputFrame]

    enum CodingKeys: String, CodingKey {
        case renderWidth = "render_w"
        case renderHeight = "render_h"
        case targetWidth = "target_w"
        case targetHeight = "target_h"
        case clipStart = "clip_start"
        case frames
    }

    static func load(from url: URL) throws -> InputManifest {
        let data: Data

        do {
            data = try Data(contentsOf: url)
        } catch {
            throw UpscalerError(
                "Cannot read manifest '\(url.path)': \(error.localizedDescription)"
            )
        }

        let manifest: InputManifest

        do {
            manifest = try JSONDecoder().decode(InputManifest.self, from: data)
        } catch {
            throw UpscalerError(
                "Invalid manifest '\(url.path)': \(error)"
            )
        }

        try manifest.validate()
        return manifest
    }

    func validate() throws {
        let dimensions = [
            ("render_w", renderWidth),
            ("render_h", renderHeight),
            ("target_w", targetWidth),
            ("target_h", targetHeight)
        ]

        for (name, value) in dimensions {
            guard value > 0, value <= 16_384 else {
                throw UpscalerError(
                    "Invalid \(name) value \(value). Expected 1...16384."
                )
            }
        }

        guard targetWidth >= renderWidth,
              targetHeight >= renderHeight else {
            throw UpscalerError(
                "Target dimensions must be at least as large as render dimensions."
            )
        }

        guard clipStart.isFinite, clipStart > 0 else {
            throw UpscalerError("clip_start must be finite and positive.")
        }

        guard !frames.isEmpty else {
            throw UpscalerError("The manifest contains no frames.")
        }

        var frameNumbers = Set<Int>()

        for frame in frames {
            guard frameNumbers.insert(frame.frame).inserted else {
                throw UpscalerError(
                    "Duplicate frame number \(frame.frame)."
                )
            }

            guard !frame.color.isEmpty,
                  !frame.depth.isEmpty,
                  !frame.motion.isEmpty else {
                throw UpscalerError(
                    "Frame \(frame.frame) contains an empty input path."
                )
            }

            guard frame.jitterX.isFinite, frame.jitterY.isFinite else {
                throw UpscalerError(
                    "Frame \(frame.frame) contains non-finite jitter."
                )
            }
        }
    }
}

struct OutputFrame: Encodable {
    let frame: Int
    let color: String
}

struct OutputManifest: Encodable {
    let backend = "metalfx"
    let origin = "top_left"
    let targetWidth: Int
    let targetHeight: Int
    let frames: [OutputFrame]

    enum CodingKeys: String, CodingKey {
        case backend
        case origin
        case targetWidth = "target_w"
        case targetHeight = "target_h"
        case frames
    }

    func write(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [
            .prettyPrinted,
            .sortedKeys,
            .withoutEscapingSlashes
        ]

        do {
            let data = try encoder.encode(self)
            try data.write(to: url, options: .atomic)
        } catch {
            throw UpscalerError(
                "Cannot write manifest '\(url.path)': \(error.localizedDescription)"
            )
        }
    }
}

// MARK: - File operations

func resolveInputPath(_ path: String, relativeTo directory: URL) -> URL {
    if (path as NSString).isAbsolutePath {
        return URL(
            fileURLWithPath: path,
            isDirectory: false
        ).standardizedFileURL
    }

    return directory
        .appendingPathComponent(path, isDirectory: false)
        .standardizedFileURL
}

func readRawFile(_ url: URL, expectedBytes: Int) throws -> Data {
    let data: Data

    do {
        data = try Data(contentsOf: url, options: .mappedIfSafe)
    } catch {
        throw UpscalerError(
            "Cannot read '\(url.path)': \(error.localizedDescription)"
        )
    }

    guard data.count == expectedBytes else {
        throw UpscalerError(
            "Invalid file size for '\(url.path)'. " +
            "Expected \(expectedBytes) bytes, found \(data.count)."
        )
    }

    return data
}

func outputFilename(for frame: Int) -> String {
    String(format: "frame_%04lld_up.f16", Int64(frame))
}

// MARK: - Input preprocessing

enum InputPlane {
    case color
    case depth(clipStart: Float)
    case motion

    var sourceBytesPerPixel: Int {
        switch self {
        case .color, .motion:
            return 8
        case .depth:
            return 4
        }
    }

    var destinationBytesPerPixel: Int {
        switch self {
        case .color:
            return 8
        case .depth, .motion:
            return 4
        }
    }
}

@inline(__always)
func reverseZ(_ z: Float, clipStart: Float) -> Float {
    guard z.isFinite, z > 0.0, z < 1.0e9 else {
        return 0.0
    }

    return min(1.0, max(0.0, clipStart / max(z, clipStart)))
}

@available(macOS 14.0, *)
func uploadPlane(
    from url: URL,
    plane: InputPlane,
    to texture: any MTLTexture,
    scratch: inout Data
) throws {
    let width = texture.width
    let height = texture.height

    let sourceRowBytes = width * plane.sourceBytesPerPixel
    let destinationRowBytes = width * plane.destinationBytesPerPixel

    let sourceData = try readRawFile(
        url,
        expectedBytes: sourceRowBytes * height
    )

    guard scratch.count >= destinationRowBytes * height else {
        throw UpscalerError("Insufficient preprocessing buffer capacity.")
    }

    try sourceData.withUnsafeBytes {
        (sourceBuffer: UnsafeRawBufferPointer) throws -> Void in

        guard let sourceBase = sourceBuffer.baseAddress else {
            throw UpscalerError("Cannot access input data '\(url.path)'.")
        }

        try scratch.withUnsafeMutableBytes {
            (destinationBuffer: UnsafeMutableRawBufferPointer) throws -> Void in

            guard let destinationBase = destinationBuffer.baseAddress else {
                throw UpscalerError("Cannot access preprocessing buffer.")
            }

            // Blender stores the bottom row first.
            // Metal texture coordinates start at the top-left corner.
            for yTop in 0..<height {
                let yBottom = height - 1 - yTop

                let sourceRow = sourceBase.advanced(
                    by: yBottom * sourceRowBytes
                )

                let destinationRow = destinationBase.advanced(
                    by: yTop * destinationRowBytes
                )

                switch plane {
                case .color:
                    // Preserve the original IEEE binary16 RGBA bit patterns.
                    destinationRow.copyMemory(
                        from: sourceRow,
                        byteCount: sourceRowBytes
                    )

                case .depth(let clipStart):
                    for x in 0..<width {
                        let offset = x * 4

                        let z = sourceRow.loadUnaligned(
                            fromByteOffset: offset,
                            as: Float.self
                        )

                        let depth = reverseZ(z, clipStart: clipStart)

                        destinationRow.storeBytes(
                            of: depth,
                            toByteOffset: offset,
                            as: Float.self
                        )
                    }

                case .motion:
                    for x in 0..<width {
                        let sourceOffset = x * 8
                        let destinationOffset = x * 4

                        let dxPrev = sourceRow.loadUnaligned(
                            fromByteOffset: sourceOffset,
                            as: UInt16.self
                        )

                        let dyPrev = sourceRow.loadUnaligned(
                            fromByteOffset: sourceOffset + 2,
                            as: UInt16.self
                        )

                        // Cycles stores RG = previous - current in bottom-left coordinates.
                        // Top-left current -> previous is (+dx_prev, -dy_prev).
                        let motionX = dxPrev
                        let motionY = dyPrev ^ UInt16(0x8000)

                        destinationRow.storeBytes(
                            of: motionX,
                            toByteOffset: destinationOffset,
                            as: UInt16.self
                        )

                        destinationRow.storeBytes(
                            of: motionY,
                            toByteOffset: destinationOffset + 2,
                            as: UInt16.self
                        )
                    }
                }
            }

            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: UnsafeRawPointer(destinationBase),
                bytesPerRow: destinationRowBytes
            )
        }
    }
}

// MARK: - Metal texture allocation

func makeTexture(
    device: any MTLDevice,
    label: String,
    format: MTLPixelFormat,
    width: Int,
    height: Int,
    storageMode: MTLStorageMode,
    usage: MTLTextureUsage
) throws -> any MTLTexture {
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: format,
        width: width,
        height: height,
        mipmapped: false
    )

    descriptor.storageMode = storageMode
    descriptor.usage = usage

    guard let texture = device.makeTexture(descriptor: descriptor) else {
        throw UpscalerError(
            "Cannot allocate \(label) texture " +
            "(\(width)x\(height), format \(format.rawValue))."
        )
    }

    texture.label = label
    return texture
}

// MARK: - MetalFX scaler

@available(macOS 14.0, *)
enum Scaler {
    case temporal(
        any MTLFXTemporalScaler,
        depth: any MTLTexture,
        motion: any MTLTexture
    )
    case spatial(any MTLFXSpatialScaler)

    var colorTextureUsage: MTLTextureUsage {
        switch self {
        case .temporal(let scaler, _, _):
            return scaler.colorTextureUsage
        case .spatial(let scaler):
            return scaler.colorTextureUsage
        }
    }

    var outputTextureUsage: MTLTextureUsage {
        switch self {
        case .temporal(let scaler, _, _):
            return scaler.outputTextureUsage
        case .spatial(let scaler):
            return scaler.outputTextureUsage
        }
    }

    static func make(
        device: any MTLDevice,
        manifest: InputManifest,
        mode: ScalingMode
    ) throws -> Scaler {
        switch mode {
        case .temporal:
            guard MTLFXTemporalScalerDescriptor.supportsDevice(device) else {
                throw UpscalerError(
                    "Temporal MetalFX scaling is unavailable on \(device.name). " +
                    "Use --mode spatial to select spatial scaling."
                )
            }

            let descriptor = MTLFXTemporalScalerDescriptor()

            descriptor.inputWidth = manifest.renderWidth
            descriptor.inputHeight = manifest.renderHeight
            descriptor.outputWidth = manifest.targetWidth
            descriptor.outputHeight = manifest.targetHeight

            descriptor.colorTextureFormat = .rgba16Float
            descriptor.depthTextureFormat = .r32Float
            descriptor.motionTextureFormat = .rg16Float
            descriptor.outputTextureFormat = .rgba16Float

            descriptor.isAutoExposureEnabled = false
            descriptor.isInputContentPropertiesEnabled = false
            descriptor.inputContentMinScale = 1.0
            descriptor.inputContentMaxScale = 1.0

            guard let scaler = descriptor.makeTemporalScaler(device: device) else {
                throw UpscalerError(
                    "Cannot create MetalFX temporal scaler for " +
                    "\(manifest.renderWidth)x\(manifest.renderHeight) -> " +
                    "\(manifest.targetWidth)x\(manifest.targetHeight)."
                )
            }

            let depthTexture = try makeTexture(
                device: device,
                label: "Reverse-Z Depth",
                format: .r32Float,
                width: manifest.renderWidth,
                height: manifest.renderHeight,
                storageMode: .shared,
                usage: scaler.depthTextureUsage.union(.shaderRead)
            )

            let motionTexture = try makeTexture(
                device: device,
                label: "Motion Vectors",
                format: .rg16Float,
                width: manifest.renderWidth,
                height: manifest.renderHeight,
                storageMode: .shared,
                usage: scaler.motionTextureUsage.union(.shaderRead)
            )

            return .temporal(
                scaler,
                depth: depthTexture,
                motion: motionTexture
            )

        case .spatial:
            guard MTLFXSpatialScalerDescriptor.supportsDevice(device) else {
                throw UpscalerError(
                    "Spatial MetalFX scaling is unavailable on \(device.name)."
                )
            }

            let descriptor = MTLFXSpatialScalerDescriptor()

            descriptor.inputWidth = manifest.renderWidth
            descriptor.inputHeight = manifest.renderHeight
            descriptor.outputWidth = manifest.targetWidth
            descriptor.outputHeight = manifest.targetHeight

            descriptor.colorTextureFormat = .rgba16Float
            descriptor.outputTextureFormat = .rgba16Float
            descriptor.colorProcessingMode = .linear

            guard let scaler = descriptor.makeSpatialScaler(device: device) else {
                throw UpscalerError(
                    "Cannot create MetalFX spatial scaler for " +
                    "\(manifest.renderWidth)x\(manifest.renderHeight) -> " +
                    "\(manifest.targetWidth)x\(manifest.targetHeight)."
                )
            }

            return .spatial(scaler)
        }
    }

    func encode(
        commandBuffer: any MTLCommandBuffer,
        colorTexture: any MTLTexture,
        outputTexture: any MTLTexture,
        frame: InputFrame,
        resetHistory: Bool
    ) {
        switch self {
        case .temporal(let scaler, let depthTexture, let motionTexture):
            scaler.inputContentWidth = colorTexture.width
            scaler.inputContentHeight = colorTexture.height

            scaler.colorTexture = colorTexture
            scaler.depthTexture = depthTexture
            scaler.motionTexture = motionTexture
            scaler.outputTexture = outputTexture

            scaler.isDepthReversed = true
            scaler.motionVectorScaleX = 1.0
            scaler.motionVectorScaleY = 1.0

            scaler.jitterOffsetX = frame.jitterX
            scaler.jitterOffsetY = -frame.jitterY

            // Unit exposure preserves the supplied linear color convention.
            scaler.preExposure = 1.0
            scaler.exposureTexture = nil

            scaler.reset = resetHistory
            scaler.encode(commandBuffer: commandBuffer)

        case .spatial(let scaler):
            scaler.inputContentWidth = colorTexture.width
            scaler.inputContentHeight = colorTexture.height

            scaler.colorTexture = colorTexture
            scaler.outputTexture = outputTexture

            scaler.encode(commandBuffer: commandBuffer)
        }
    }
}

// MARK: - Upscaling pipeline

@available(macOS 14.0, *)
final class MetalFXUpscaler {
    private let commandQueue: any MTLCommandQueue
    private let scaler: Scaler

    private let colorTexture: any MTLTexture
    private let outputTexture: any MTLTexture
    private let readbackTexture: any MTLTexture

    private let clipStart: Float
    private let inputDirectory: URL

    // Reuse CPU allocations across frames.
    private var uploadScratch: Data
    private var outputData: Data

    init(
        manifest: InputManifest,
        inputDirectory: URL,
        mode: ScalingMode
    ) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw UpscalerError("No Metal device is available.")
        }

        guard device.hasUnifiedMemory else {
            throw UpscalerError(
                "This upscaler requires a unified-memory Metal device."
            )
        }

        guard let queue = device.makeCommandQueue() else {
            throw UpscalerError("Cannot create a Metal command queue.")
        }

        queue.label = "MetalFX Upscaling Queue"

        let effect = try Scaler.make(
            device: device,
            manifest: manifest,
            mode: mode
        )

        let color = try makeTexture(
            device: device,
            label: "Linear RGBA Input",
            format: .rgba16Float,
            width: manifest.renderWidth,
            height: manifest.renderHeight,
            storageMode: .shared,
            usage: effect.colorTextureUsage.union(.shaderRead)
        )

        // MetalFX requires a private output texture.
        // A subsequent blit makes its contents accessible to the CPU.
        let outputUsage: MTLTextureUsage = [
            .shaderWrite,
            .shaderRead,
            .renderTarget
        ]

        let output = try makeTexture(
            device: device,
            label: "MetalFX Output",
            format: .rgba16Float,
            width: manifest.targetWidth,
            height: manifest.targetHeight,
            storageMode: .private,
            usage: effect.outputTextureUsage.union(outputUsage)
        )

        let readback = try makeTexture(
            device: device,
            label: "CPU Readback",
            format: .rgba16Float,
            width: manifest.targetWidth,
            height: manifest.targetHeight,
            storageMode: .shared,
            usage: .shaderRead
        )

        self.commandQueue = queue
        self.scaler = effect
        self.colorTexture = color
        self.outputTexture = output
        self.readbackTexture = readback
        self.clipStart = manifest.clipStart
        self.inputDirectory = inputDirectory

        self.uploadScratch = Data(
            count: manifest.renderWidth * manifest.renderHeight * 8
        )

        self.outputData = Data(
            count: manifest.targetWidth * manifest.targetHeight * 8
        )
    }

    private func uploadInputs(for frame: InputFrame) throws {
        let colorURL = resolveInputPath(
            frame.color,
            relativeTo: inputDirectory
        )

        try uploadPlane(
            from: colorURL,
            plane: .color,
            to: colorTexture,
            scratch: &uploadScratch
        )

        if case .temporal(_, let depthTexture, let motionTexture) = scaler {
            let depthURL = resolveInputPath(
                frame.depth,
                relativeTo: inputDirectory
            )

            let motionURL = resolveInputPath(
                frame.motion,
                relativeTo: inputDirectory
            )

            try uploadPlane(
                from: depthURL,
                plane: .depth(clipStart: clipStart),
                to: depthTexture,
                scratch: &uploadScratch
            )

            try uploadPlane(
                from: motionURL,
                plane: .motion,
                to: motionTexture,
                scratch: &uploadScratch
            )
        }
    }

    private func execute(
        frame: InputFrame,
        resetHistory: Bool
    ) throws {
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw UpscalerError("Cannot create a Metal command buffer.")
        }

        commandBuffer.label = "MetalFX Frame \(frame.frame)"

        scaler.encode(
            commandBuffer: commandBuffer,
            colorTexture: colorTexture,
            outputTexture: outputTexture,
            frame: frame,
            resetHistory: resetHistory
        )

        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw UpscalerError("Cannot create a readback blit encoder.")
        }

        blit.label = "Copy Upscaled Frame to Shared Memory"
        blit.copy(from: outputTexture, to: readbackTexture)
        blit.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if commandBuffer.status == .error {
            let detail = commandBuffer.error?.localizedDescription
                ?? "Unknown Metal command buffer error."

            throw UpscalerError("Metal GPU execution failed: \(detail)")
        }

        guard commandBuffer.status == .completed else {
            throw UpscalerError(
                "Unexpected Metal command buffer status " +
                "\(commandBuffer.status.rawValue)."
            )
        }
    }

    private func writeOutput(to url: URL) throws {
        let width = readbackTexture.width
        let height = readbackTexture.height
        let bytesPerRow = width * 8
        let texture = readbackTexture

        // The GPU has completed the blit into unified shared memory.
        // Preserve top-left origin and tightly packed RGBA16Float rows.
        try outputData.withUnsafeMutableBytes {
            (buffer: UnsafeMutableRawBufferPointer) throws -> Void in

            guard let baseAddress = buffer.baseAddress else {
                throw UpscalerError("Cannot access the output buffer.")
            }

            texture.getBytes(
                baseAddress,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0
            )
        }

        do {
            try outputData.write(to: url, options: .atomic)
        } catch {
            throw UpscalerError(
                "Cannot write '\(url.path)': \(error.localizedDescription)"
            )
        }
    }

    func process(
        frame: InputFrame,
        resetHistory: Bool,
        outputURL: URL
    ) throws {
        try uploadInputs(for: frame)
        try execute(frame: frame, resetHistory: resetHistory)
        try writeOutput(to: outputURL)
    }
}

// MARK: - Application

@available(macOS 14.0, *)
func run(options: Options) throws {
    let manifest = try InputManifest.load(from: options.manifestURL)

    let inputDirectory = options.manifestURL.deletingLastPathComponent()

    do {
        try FileManager.default.createDirectory(
            at: options.outputDirectory,
            withIntermediateDirectories: true,
            attributes: nil
        )
    } catch {
        throw UpscalerError(
            "Cannot create output directory " +
            "'\(options.outputDirectory.path)': \(error.localizedDescription)"
        )
    }

    // Keep one scaler alive for the entire sequence to retain temporal history.
    let upscaler = try MetalFXUpscaler(
        manifest: manifest,
        inputDirectory: inputDirectory,
        mode: options.mode
    )

    var outputFrames: [OutputFrame] = []
    outputFrames.reserveCapacity(manifest.frames.count)

    // Manifest order defines the temporal sequence.
    var previousFrameNumber: Int? = nil
    for (index, frame) in manifest.frames.enumerated() {
        let filename = outputFilename(for: frame.frame)

        let outputURL = options.outputDirectory.appendingPathComponent(
            filename,
            isDirectory: false
        )

        let resetHistory = index == 0 || previousFrameNumber.map { frame.frame - $0 != 1 } ?? true

        do {
            try autoreleasepool {
                try upscaler.process(
                    frame: frame,
                    resetHistory: resetHistory,
                    outputURL: outputURL
                )
            }
        } catch {
            throw UpscalerError(
                "Frame \(frame.frame) failed: \(error.localizedDescription)"
            )
        }
        previousFrameNumber = frame.frame

        outputFrames.append(
            OutputFrame(frame: frame.frame, color: filename)
        )

        print(
            "[\(index + 1)/\(manifest.frames.count)] " +
            "Frame \(frame.frame) -> \(filename)"
        )
    }

    let outputManifest = OutputManifest(
        targetWidth: manifest.targetWidth,
        targetHeight: manifest.targetHeight,
        frames: outputFrames
    )

    let outputManifestURL = options.outputDirectory.appendingPathComponent(
        "upscaled_manifest.json",
        isDirectory: false
    )

    try outputManifest.write(to: outputManifestURL)

    print("Wrote \(outputManifestURL.path)")
}

// MARK: - Entry point

let arguments = Array(CommandLine.arguments.dropFirst())

if arguments.contains("--help") || arguments.contains("-h") {
    print(Options.usage)
    exit(0)
}

if arguments.contains("--probe") {
    guard #available(macOS 14.0, *) else {
        FileHandle.standardError.write(Data("Error: macOS 14.0 or later is required.\n".utf8))
        exit(1)
    }
    guard let device = MTLCreateSystemDefaultDevice() else {
        FileHandle.standardError.write(Data("Error: No Metal device is available.\n".utf8))
        exit(1)
    }
    guard device.hasUnifiedMemory else {
        FileHandle.standardError.write(Data("Error: Unified-memory Metal device required.\n".utf8))
        exit(1)
    }
    guard device.makeCommandQueue() != nil else {
        FileHandle.standardError.write(Data("Error: Cannot create Metal command queue.\n".utf8))
        exit(1)
    }
    guard MTLFXTemporalScalerDescriptor.supportsDevice(device) else {
        FileHandle.standardError.write(Data("Error: Device '\(device.name)' does not support MetalFX temporal scaling.\n".utf8))
        exit(1)
    }
    print("OK: \(device.name)")
    exit(0)
}

do {
    let options = try Options.parse(arguments)

    if #available(macOS 14.0, *) {
        try run(options: options)
    } else {
        throw UpscalerError("macOS 14.0 or later is required.")
    }
} catch {
    let message = "Error: \(error.localizedDescription)\n"
    FileHandle.standardError.write(Data(message.utf8))
    exit(1)
}
