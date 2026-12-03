import CoreText
import Foundation

enum FontLoader {
    static func registerBundledFonts(preferred: String = "Roboto") -> String {
        let fm = FileManager.default
        var candidateDirs: [URL] = []

        if let resURL = Bundle.main.resourceURL {
            candidateDirs.append(resURL.appendingPathComponent("fonts/Roboto"))
        }
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        candidateDirs.append(cwd.appendingPathComponent("assets/fonts/Roboto"))
        candidateDirs.append(cwd.appendingPathComponent("../../assets/fonts/Roboto"))

        var loadedRoboto = false
        for dir in candidateDirs where fm.fileExists(atPath: dir.path) {
            if let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
                for file in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                    let ext = file.pathExtension.lowercased()
                    if ext == "ttf" || ext == "otf" {
                        CTFontManagerRegisterFontsForURL(file as CFURL, .process, nil)
                        if file.lastPathComponent.lowercased().contains("roboto") {
                            loadedRoboto = true
                        }
                    }
                }
            }
        }

        if loadedRoboto {
            return "Roboto"
        }
        return preferred.isEmpty ? "Arial" : preferred
    }
}
