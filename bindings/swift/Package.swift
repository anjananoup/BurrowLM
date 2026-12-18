// swift-tools-version:5.9
// Build OdlCore.xcframework first: ./scripts/build-apple.sh
import PackageDescription

let package = Package(
    name: "OnDeviceLLM",
    platforms: [.iOS(.v15), .macOS(.v13)],
    products: [
        .library(name: "OnDeviceLLM", targets: ["OnDeviceLLM"]),
    ],
    targets: [
        .binaryTarget(name: "OdlCore", path: "OdlCore.xcframework"),
        .target(
            name: "OnDeviceLLM",
            dependencies: ["OdlCore"],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedLibrary("c++"),
            ]
        ),
    ]
)
