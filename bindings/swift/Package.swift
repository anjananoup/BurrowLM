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
    ]
)
