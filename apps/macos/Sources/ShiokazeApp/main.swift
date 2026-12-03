import AppKit
import Foundation

let args = CommandLine.arguments
if let idx = args.firstIndex(of: "--self-test") {
    let targetPath: String
    if idx + 1 < args.count {
        targetPath = args[idx + 1]
    } else {
        fputs("Usage: Shiokaze --self-test <image_path>\n", stderr)
        exit(2)
    }

    let settings = CoreBridge.loadSettings()
    let loadedFont = FontLoader.registerBundledFonts(preferred: settings.font_family)
    let bridge = CoreBridge()
    do {
        try bridge.initialize()
        let summary = try bridge.selfTestImage(path: targetPath)
        print("Font: \(loadedFont) | Provider: \(settings.provider) | \(summary)")
        bridge.destroy()
        exit(0)
    } catch {
        fputs("Self-test error: \(error.localizedDescription)\n", stderr)
        bridge.destroy()
        exit(1)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
app.applicationIconImage = AppIcon.makeBadgeIcon(size: 128)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
