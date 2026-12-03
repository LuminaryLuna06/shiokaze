import AppKit
import CoreGraphics
import Foundation
import ScreenCaptureKit

struct CapturedFrame {
    let bytes: [UInt8]
    let width: UInt32
    let height: UInt32
    let bytesPerRow: UInt32
    let originX: Int32
    let originY: Int32
    let logicalW: Float
    let logicalH: Float
}

enum ScreenCapture {
    static func capture(region: [Int32]?) async throws -> CapturedFrame {
        let content = try await SCShareableContent.excludingDesktopWindows(
            false,
            onScreenWindowsOnly: true
        )
        let mainId = CGMainDisplayID()
        guard let display = content.displays.first(where: { $0.displayID == mainId })
            ?? content.displays.first
        else {
            throw NSError(
                domain: "ShiokazeCapture",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No active display available for capture."]
            )
        }

        let myPid = ProcessInfo.processInfo.processIdentifier
        let excludedApps = content.applications.filter { $0.processID == myPid }
        let filter = SCContentFilter(
            display: display,
            excludingApplications: excludedApps,
            exceptingWindows: []
        )

        let displayBounds = CGDisplayBounds(display.displayID)
        let scale = CGFloat(display.width) / max(1.0, displayBounds.width)

        let config = SCStreamConfiguration()
        config.showsCursor = false
        config.capturesAudio = false

        let originX: Int32
        let originY: Int32
        let logicalW: Float
        let logicalH: Float

        if let region, region.count == 4, region[2] > 10, region[3] > 10 {
            let rx = CGFloat(region[0])
            let ry = CGFloat(region[1])
            let rw = CGFloat(region[2])
            let rh = CGFloat(region[3])
            config.sourceRect = CGRect(
                x: rx - displayBounds.origin.x,
                y: ry - displayBounds.origin.y,
                width: rw,
                height: rh
            )
            config.width = max(16, Int((rw * scale).rounded()))
            config.height = max(16, Int((rh * scale).rounded()))
            originX = region[0]
            originY = region[1]
            logicalW = Float(rw)
            logicalH = Float(rh)
        } else {
            config.width = display.width
            config.height = display.height
            originX = Int32(displayBounds.origin.x.rounded())
            originY = Int32(displayBounds.origin.y.rounded())
            logicalW = Float(displayBounds.width)
            logicalH = Float(displayBounds.height)
        }

        let cgImage = try await SCScreenshotManager.captureImage(
            contentFilter: filter,
            configuration: config
        )

        let pw = cgImage.width
        let ph = cgImage.height
        let bpr = pw * 4
        var buffer = [UInt8](repeating: 0, count: bpr * ph)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo =
            CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

        let ok: Bool = buffer.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress,
                  let ctx = CGContext(
                      data: base,
                      width: pw,
                      height: ph,
                      bitsPerComponent: 8,
                      bytesPerRow: bpr,
                      space: colorSpace,
                      bitmapInfo: bitmapInfo
                  )
            else { return false }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: pw, height: ph))
            return true
        }
        guard ok else {
            throw NSError(
                domain: "ShiokazeCapture",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed converting CGImage to BGRA buffer."]
            )
        }

        return CapturedFrame(
            bytes: buffer,
            width: UInt32(pw),
            height: UInt32(ph),
            bytesPerRow: UInt32(bpr),
            originX: originX,
            originY: originY,
            logicalW: logicalW,
            logicalH: logicalH
        )
    }
}
