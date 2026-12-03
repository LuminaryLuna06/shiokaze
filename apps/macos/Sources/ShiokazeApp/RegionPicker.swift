import AppKit
import CoreGraphics

final class RegionPickerController {
    var onPicked: (([Int32]?) -> Void)?

    private var window: PickerWindow?
    private var pickerView: RegionPickerView?

    func begin() {
        let frame = NSScreen.screens.first?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let win = PickerWindow(
            contentRect: frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        win.isOpaque = false
        win.backgroundColor = .clear
        win.level = .statusBar
        win.hidesOnDeactivate = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        win.sharingType = .none
        win.acceptsMouseMovedEvents = true

        let view = RegionPickerView(frame: NSRect(origin: .zero, size: frame.size))
        view.onPicked = { [weak self] rect in
            self?.close()
            if let rect {
                let bounds = CGDisplayBounds(CGMainDisplayID())
                self?.onPicked?([
                    Int32(bounds.origin.x + rect.origin.x),
                    Int32(bounds.origin.y + rect.origin.y),
                    Int32(rect.width),
                    Int32(rect.height),
                ])
            } else {
                self?.onPicked?(nil)
            }
        }
        view.onCancel = { [weak self] in
            self?.close()
        }

        win.contentView = view
        win.makeKeyAndOrderFront(nil)
        win.makeFirstResponder(view)
        NSApp.activate(ignoringOtherApps: true)
        NSCursor.crosshair.set()

        self.window = win
        self.pickerView = view
    }

    private func close() {
        NSCursor.arrow.set()
        window?.orderOut(nil)
        window = nil
        pickerView = nil
    }
}

private final class PickerWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

private final class RegionPickerView: NSView {
    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    var onPicked: ((CGRect?) -> Void)?
    var onCancel: (() -> Void)?

    private var startPt: CGPoint?
    private var endPt: CGPoint?

    private func selectionRect() -> CGRect {
        guard let s = startPt, let e = endPt else { return .null }
        return CGRect(
            x: min(s.x, e.x),
            y: min(s.y, e.y),
            width: abs(e.x - s.x),
            height: abs(e.y - s.y)
        )
    }

    override func resetCursorRects() {
        addCursorRect(bounds, cursor: .crosshair)
    }

    override func mouseDown(with event: NSEvent) {
        startPt = convert(event.locationInWindow, from: nil)
        endPt = startPt
        needsDisplay = true
    }

    override func mouseDragged(with event: NSEvent) {
        if startPt != nil {
            endPt = convert(event.locationInWindow, from: nil)
            needsDisplay = true
        }
    }

    override func mouseUp(with event: NSEvent) {
        guard startPt != nil else { return }
        endPt = convert(event.locationInWindow, from: nil)
        let sel = selectionRect()
        startPt = nil
        endPt = nil
        if sel.width >= 40 && sel.height >= 40 {
            onPicked?(sel.integral)
        } else {
            onCancel?()
        }
    }

    override func rightMouseDown(with event: NSEvent) {
        onCancel?()
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 { // Esc
            onCancel?()
        } else if event.keyCode == 3 || event.charactersIgnoringModifiers?.lowercased() == "f" {
            onPicked?(nil)
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.clear(bounds)
        ctx.setFillColor(red: 15.0 / 255.0, green: 23.0 / 255.0, blue: 42.0 / 255.0, alpha: 0.42)
        ctx.fill(bounds)

        let sel = selectionRect()
        if !sel.isNull && sel.width > 1 && sel.height > 1 {
            ctx.saveGState()
            ctx.setBlendMode(.clear)
            ctx.fill(sel)
            ctx.restoreGState()

            ctx.setStrokeColor(red: 14.0 / 255.0, green: 165.0 / 255.0, blue: 233.0 / 255.0, alpha: 1.0)
            ctx.setLineWidth(2.0)
            ctx.stroke(sel)

            let dimText = "\(Int(sel.width)) × \(Int(sel.height))"
            let badge = CGRect(
                x: max(8, sel.maxX - 96),
                y: min(bounds.height - 34, sel.maxY + 8),
                width: 96,
                height: 24
            )
            let badgePath = CGPath(roundedRect: badge, cornerWidth: 6, cornerHeight: 6, transform: nil)
            ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 0.94)
            ctx.addPath(badgePath)
            ctx.fillPath()

            let style = NSMutableParagraphStyle()
            style.alignment = .center
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 11, weight: .semibold),
                .foregroundColor: NSColor(calibratedRed: 15.0 / 255.0, green: 23.0 / 255.0, blue: 42.0 / 255.0, alpha: 1.0),
                .paragraphStyle: style,
            ]
            (dimText as NSString).draw(in: badge.offsetBy(dx: 0, dy: 4), withAttributes: attrs)
        } else {
            let pillW = min(560, bounds.width - 40)
            let pill = CGRect(x: (bounds.width - pillW) * 0.5, y: 28, width: pillW, height: 42)
            let path = CGPath(roundedRect: pill, cornerWidth: 12, cornerHeight: 12, transform: nil)
            ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 0.94)
            ctx.addPath(path)
            ctx.fillPath()
            ctx.setStrokeColor(red: 226.0 / 255.0, green: 234.0 / 255.0, blue: 242.0 / 255.0, alpha: 1.0)
            ctx.setLineWidth(1.0)
            ctx.addPath(path)
            ctx.strokePath()

            let style = NSMutableParagraphStyle()
            style.alignment = .center
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 13, weight: .semibold),
                .foregroundColor: NSColor(calibratedRed: 15.0 / 255.0, green: 23.0 / 255.0, blue: 42.0 / 255.0, alpha: 1.0),
                .paragraphStyle: style,
            ]
            let msg = "Drag a reading area  •  F for Full Screen  •  Esc to cancel"
            (msg as NSString).draw(in: pill.offsetBy(dx: 0, dy: 12), withAttributes: attrs)
        }
    }
}
