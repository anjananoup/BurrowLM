// swift-tools-version:5.9
// Build BurrowLMCore.xcframework first: ./scripts/build-apple.sh
import PackageDescription

let package = Package(
    name: "BurrowLM",
    platforms: [.iOS(.v15), .macOS(.v13)],
    products: [
        .library(name: "BurrowLM", targets: ["BurrowLM"]),
    ],
    targets: [
        .binaryTarget(name: "BurrowLMCore", path: "BurrowLMCore.xcframework"),
        .target(
            name: "BurrowLM",
            dependencies: ["BurrowLMCore"],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedLibrary("c++"),
            ]
        ),
        // Runs the Swift API end to end. Set BRW_TEST_MODEL to a small chat GGUF model
        // (and optionally BRW_TEST_EMBED_MODEL to an embedding model); without it the
        // model tests are skipped. `swift test` (macOS) or `xcodebuild test`.
        .testTarget(
            name: "BurrowLMTests",
            dependencies: ["BurrowLM"]
        ),
    ]
)
