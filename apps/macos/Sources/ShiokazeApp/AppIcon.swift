import AppKit

enum AppIcon {
    static func makeBadgeIcon(size: CGFloat = 26) -> NSImage {
        let img = NSImage(size: NSSize(width: size, height: size))
        img.lockFocus()
        let rect = NSRect(x: 1, y: 1, width: size - 2, height: size - 2)
        let bgPath = NSBezierPath(roundedRect: rect, xRadius: size * 0.28, yRadius: size * 0.28)
        let grad = NSGradient(
            starting: NSColor(calibratedRed: 0.055, green: 0.647, blue: 0.914, alpha: 1.0),
            ending: NSColor(calibratedRed: 0.051, green: 0.580, blue: 0.533, alpha: 1.0)
        )
        grad?.draw(in: bgPath, angle: -45)

        // Stylized ocean wave ("Shiokaze")
        let wave = NSBezierPath()
        wave.lineCapStyle = .round
        wave.lineJoinStyle = .round
        wave.lineWidth = max(1.8, size * 0.095)
        wave.move(to: NSPoint(x: size * 0.18, y: size * 0.42))
        wave.curve(
            to: NSPoint(x: size * 0.54, y: size * 0.62),
            controlPoint1: NSPoint(x: size * 0.30, y: size * 0.68),
            controlPoint2: NSPoint(x: size * 0.44, y: size * 0.68)
        )
        wave.curve(
            to: NSPoint(x: size * 0.84, y: size * 0.46),
            controlPoint1: NSPoint(x: size * 0.64, y: size * 0.56),
            controlPoint2: NSPoint(x: size * 0.72, y: size * 0.38)
        )
        NSColor.white.setStroke()
        wave.stroke()

        // Foam crest dot
        let dotSize = size * 0.13
        let dotRect = NSRect(
            x: size * 0.66 - dotSize * 0.5,
            y: size * 0.68 - dotSize * 0.5,
            width: dotSize,
            height: dotSize
        )
        NSColor(calibratedWhite: 1.0, alpha: 0.92).setFill()
        NSBezierPath(ovalIn: dotRect).fill()

        img.unlockFocus()
        return img
    }

    static func makeTrayIcon(size: CGFloat = 18) -> NSImage {
        let img = makeBadgeIcon(size: size)
        img.isTemplate = false
        return img
    }
}
