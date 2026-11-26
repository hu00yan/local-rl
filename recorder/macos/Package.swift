// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "localrl-recorder",
    platforms: [.macOS(.v13)],
    products: [.executable(name: "localrl-recorder", targets: ["localrl-recorder"])],
    targets: [
        // Platform-independent: schema, redaction policy, key coalescing, JSONL writer, consent.
        .target(name: "RecorderCore"),
        // macOS glue: CGEventTap, Accessibility (AX), NSWorkspace, optional screenshots.
        .executableTarget(name: "localrl-recorder", dependencies: ["RecorderCore"]),
        .testTarget(name: "RecorderCoreTests", dependencies: ["RecorderCore"]),
    ]
)
