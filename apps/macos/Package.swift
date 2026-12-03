// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "ShiokazeApp",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "ShiokazeApp", targets: ["ShiokazeApp"])
    ],
    targets: [
        .target(
            name: "CShiokaze",
            path: "Sources/CShiokaze",
            publicHeadersPath: "include"
        ),
        .executableTarget(
            name: "ShiokazeApp",
            dependencies: ["CShiokaze"],
            path: "Sources/ShiokazeApp",
            linkerSettings: [
                .unsafeFlags([
                    "-L../../target/release",
                    "-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks",
                    "-Xlinker", "-rpath", "-Xlinker", "../../target/release"
                ]),
                .linkedLibrary("shiokaze_ffi"),
                .linkedFramework("AppKit"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreText"),
            ]
        )
    ]
)
