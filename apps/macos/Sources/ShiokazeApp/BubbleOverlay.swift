import AppKit
import CoreGraphics
import Foundation

private struct CachedBubbleLayout {
    let textBox: CGRect
    let fontSize: CGFloat
    let fittedText: String
}

private struct BubblePathEntry {
    let index: Int
    let item: OverlayBubble
    let path: CGPath
}

final class BubbleOverlayController {
    private let window: NSWindow
    private let view: BubbleOverlayView
    private var screenFrame: CGRect
    var fontFamily: String {
        didSet { view.fontFamily = fontFamily; view.clearLayoutCache(); view.needsDisplay = true }
    }
    var minFontSize: Int {
        didSet { view.minFontSize = minFontSize; view.clearLayoutCache(); view.needsDisplay = true }
    }
    var maxFontSize: Int {
        didSet { view.maxFontSize = maxFontSize; view.clearLayoutCache(); view.needsDisplay = true }
    }
    var hideOnHover: Bool {
        didSet {
            if !hideOnHover {
                hoveredIndices.removeAll()
                view.hoveredIndices = []
            }
            syncHoverTimer()
        }
    }

    private(set) var items: [OverlayBubble] = []
    private(set) var hiddenByUser: Bool = false
    private var hoveredIndices: Set<Int> = []
    private var cachedPaths: [BubblePathEntry] = []
    private var hoverTimer: Timer?

    init(
        fontFamily: String = "Roboto",
        minFontSize: Int = 6,
        maxFontSize: Int = 28,
        hideOnHover: Bool = true
    ) {
        self.screenFrame = NSScreen.screens.first?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        self.fontFamily = fontFamily
        self.minFontSize = minFontSize
        self.maxFontSize = maxFontSize
        self.hideOnHover = hideOnHover

        self.view = BubbleOverlayView(frame: NSRect(origin: .zero, size: screenFrame.size))
        self.view.fontFamily = fontFamily
        self.view.minFontSize = minFontSize
        self.view.maxFontSize = maxFontSize

        self.window = NSWindow(
            contentRect: screenFrame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.level = .statusBar
        window.hidesOnDeactivate = false
        window.canHide = false
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        window.sharingType = .none
        window.contentView = view
    }

    func setHideFromCapture(_ hidden: Bool) {
        window.sharingType = hidden ? .none : .readOnly
    }

    func setItems(_ newItems: [OverlayBubble]) {
        if newItems.isEmpty {
            clearItems()
            return
        }
        if let primary = NSScreen.screens.first?.frame, primary != screenFrame {
            screenFrame = primary
            window.setFrame(primary, display: false)
            view.frame = NSRect(origin: .zero, size: primary.size)
        }
        items = newItems
        hoveredIndices.removeAll()
        rebuildCachedPaths()
        view.updateEntries(cachedPaths)
        if !hiddenByUser && !window.isVisible {
            window.orderFrontRegardless()
        }
        syncHoverTimer()
        checkHover()
        view.needsDisplay = true
    }

    func clearItems() {
        items = []
        cachedPaths = []
        hoveredIndices.removeAll()
        view.hoveredIndices = []
        view.updateEntries([])
        view.clearLayoutCache()
        syncHoverTimer()
        view.needsDisplay = true
        window.orderOut(nil)
    }

    func setSuppressed(_ suppressed: Bool) {
        hiddenByUser = suppressed
        if suppressed {
            hoveredIndices.removeAll()
            view.hoveredIndices = []
            window.orderOut(nil)
        } else if !items.isEmpty {
            window.orderFrontRegardless()
            checkHover()
        }
        syncHoverTimer()
        view.needsDisplay = true
    }

    private func rebuildCachedPaths() {
        cachedPaths = items.enumerated().compactMap { idx, item in
            guard !item.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return nil
            }
            return BubblePathEntry(index: idx, item: item, path: buildBubblePath(item: item))
        }
    }

    private func buildBubblePath(item: OverlayBubble) -> CGPath {
        let path = CGMutablePath()
        if let poly = item.polygon, poly.count >= 3 {
            path.move(to: CGPoint(x: CGFloat(poly[0][0]), y: CGFloat(poly[0][1])))
            for pt in poly.dropFirst() {
                path.addLine(to: CGPoint(x: CGFloat(pt[0]), y: CGFloat(pt[1])))
            }
            path.closeSubpath()
        } else {
            let rect = CGRect(
                x: CGFloat(item.x),
                y: CGFloat(item.y),
                width: CGFloat(item.w),
                height: CGFloat(item.h)
            )
            let r = min(8.0, rect.width * 0.14, rect.height * 0.14)
            path.addRoundedRect(in: rect, cornerWidth: r, cornerHeight: r)
        }
        return path
    }

    private func syncHoverTimer() {
        let shouldRun = hideOnHover && !hiddenByUser && !cachedPaths.isEmpty && window.isVisible
        if shouldRun {
            if hoverTimer == nil {
                hoverTimer = Timer.scheduledTimer(withTimeInterval: 0.045, repeats: true) { [weak self] _ in
                    self?.checkHover()
                }
            }
        } else {
            hoverTimer?.invalidate()
            hoverTimer = nil
        }
    }

    private func checkHover() {
        guard hideOnHover, !hiddenByUser, !cachedPaths.isEmpty else {
            if !hoveredIndices.isEmpty {
                hoveredIndices.removeAll()
                view.hoveredIndices = []
                view.needsDisplay = true
            }
            return
        }
        let mouse = NSEvent.mouseLocation
        let localPt = CGPoint(
            x: mouse.x - screenFrame.minX,
            y: screenFrame.maxY - mouse.y
        )
        var next = Set<Int>()
        for entry in cachedPaths {
            if entry.path.contains(localPt) {
                next.insert(entry.index)
            }
        }
        if next != hoveredIndices {
            hoveredIndices = next
            view.hoveredIndices = next
            view.needsDisplay = true
        }
    }
}

private final class BubbleOverlayView: NSView {
    override var isFlipped: Bool { true }

    var fontFamily: String = "Roboto"
    var minFontSize: Int = 6
    var maxFontSize: Int = 28
    var hoveredIndices: Set<Int> = []

    private var entries: [BubblePathEntry] = []
    private var layoutCache: [String: CachedBubbleLayout] = [:]

    func updateEntries(_ newEntries: [BubblePathEntry]) {
        entries = newEntries
        let validKeys = Set(newEntries.map { cacheKey(for: $0.item) })
        layoutCache = layoutCache.filter { validKeys.contains($0.key) }
    }

    func clearLayoutCache() {
        layoutCache.removeAll()
    }

    private func cacheKey(for item: OverlayBubble) -> String {
        let polyCount = item.polygon?.count ?? 0
        return "\(item.x)|\(item.y)|\(item.w)|\(item.h)|\(polyCount)|\(item.text)|\(fontFamily)|\(minFontSize)|\(maxFontSize)"
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext, !entries.isEmpty else { return }
        ctx.clear(bounds)
        ctx.setShouldAntialias(true)

        for entry in entries {
            if hoveredIndices.contains(entry.index) {
                continue
            }
            let item = entry.item
            let bgR = CGFloat(item.bg_rgb.count > 0 ? item.bg_rgb[0] : 255) / 255.0
            let bgG = CGFloat(item.bg_rgb.count > 1 ? item.bg_rgb[1] : 255) / 255.0
            let bgB = CGFloat(item.bg_rgb.count > 2 ? item.bg_rgb[2] : 255) / 255.0
            ctx.setFillColor(red: bgR, green: bgG, blue: bgB, alpha: 1.0)
            ctx.addPath(entry.path)
            ctx.fillPath()

            let key = cacheKey(for: item)
            let layout: CachedBubbleLayout
            if let hit = layoutCache[key] {
                layout = hit
            } else {
                let textBox = inscribedBox(path: entry.path, item: item)
                let (fontSize, fittedText) = fitFont(
                    text: item.text,
                    box: textBox,
                    path: (item.polygon != nil) ? entry.path : nil
                )
                layout = CachedBubbleLayout(
                    textBox: textBox,
                    fontSize: fontSize,
                    fittedText: fittedText
                )
                layoutCache[key] = layout
            }

            let fgR = CGFloat(item.fg_rgb.count > 0 ? item.fg_rgb[0] : 20) / 255.0
            let fgG = CGFloat(item.fg_rgb.count > 1 ? item.fg_rgb[1] : 20) / 255.0
            let fgB = CGFloat(item.fg_rgb.count > 2 ? item.fg_rgb[2] : 20) / 255.0
            let fgColor = NSColor(calibratedRed: fgR, green: fgG, blue: fgB, alpha: 1.0)
            let attrs = makeAttributes(fontSize: layout.fontSize, color: fgColor)
            let attrStr = NSAttributedString(string: layout.fittedText, attributes: attrs)
            let measured = attrStr.boundingRect(
                with: NSSize(width: layout.textBox.width, height: CGFloat.greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading]
            )
            let dy = max(0, (layout.textBox.height - measured.height) * 0.5)
            let drawRect = CGRect(
                x: layout.textBox.origin.x,
                y: layout.textBox.origin.y + dy,
                width: layout.textBox.width,
                height: measured.height + 2
            )
            attrStr.draw(with: drawRect, options: [.usesLineFragmentOrigin, .usesFontLeading])
        }
    }

    private func makeFont(size: CGFloat) -> NSFont {
        if let f = NSFont(name: fontFamily, size: size) {
            return NSFontManager.shared.convert(f, toHaveTrait: .boldFontMask)
        }
        return NSFont.systemFont(ofSize: size, weight: .medium)
    }

    private func makeAttributes(fontSize: CGFloat, color: NSColor) -> [NSAttributedString.Key: Any] {
        let style = NSMutableParagraphStyle()
        style.alignment = .center
        style.lineBreakMode = .byWordWrapping
        return [
            .font: makeFont(size: fontSize),
            .foregroundColor: color,
            .paragraphStyle: style,
        ]
    }

    private func boundsInsidePath(_ rect: CGRect, path: CGPath) -> Bool {
        let cx = rect.midX
        let cy = rect.midY
        let pts = [
            CGPoint(x: rect.minX, y: rect.minY),
            CGPoint(x: rect.maxX, y: rect.minY),
            CGPoint(x: rect.minX, y: rect.maxY),
            CGPoint(x: rect.maxX, y: rect.maxY),
            CGPoint(x: cx, y: rect.minY),
            CGPoint(x: cx, y: rect.maxY),
            CGPoint(x: rect.minX, y: cy),
            CGPoint(x: rect.maxX, y: cy),
        ]
        return pts.allSatisfy { path.contains($0) }
    }

    private func inscribedBox(path: CGPath, item: OverlayBubble) -> CGRect {
        if item.polygon == nil {
            let rect = CGRect(x: CGFloat(item.x), y: CGFloat(item.y), width: CGFloat(item.w), height: CGFloat(item.h))
            let padX = max(2.0, rect.width * 0.04)
            let padY = max(2.0, rect.height * 0.04)
            return rect.insetBy(dx: padX, dy: padY)
        }

        let br = path.boundingBoxOfPath
        if br.width < 16 || br.height < 16 {
            return br
        }

        var bestRect: CGRect?
        var bestArea: CGFloat = 0

        for frac in [CGFloat(0.30), 0.40, 0.50, 0.60, 0.70] {
            let y = br.minY + br.height * frac
            var runs: [(CGFloat, CGFloat)] = []
            var runStart: CGFloat? = nil
            var prevX = br.minX
            for i in 1..<28 {
                let x = br.minX + br.width * (CGFloat(i) / 28.0)
                if path.contains(CGPoint(x: x, y: y)) {
                    if runStart == nil { runStart = x }
                } else if let rs = runStart {
                    runs.append((rs, prevX))
                    runStart = nil
                }
                prevX = x
            }
            if let rs = runStart {
                runs.append((rs, br.minX + br.width * (27.0 / 28.0)))
            }
            guard let longest = runs.max(by: { ($0.1 - $0.0) < ($1.1 - $1.0) }) else {
                continue
            }
            let chordW = longest.1 - longest.0
            if chordW < 12 { continue }
            let cx = (longest.0 + longest.1) * 0.5

            var yTop = y
            var yBot = y
            for j in 1..<28 {
                let cy = y - br.height * (CGFloat(j) / 28.0)
                if path.contains(CGPoint(x: cx, y: cy)) { yTop = cy } else { break }
            }
            for j in 1..<28 {
                let cy = y + br.height * (CGFloat(j) / 28.0)
                if path.contains(CGPoint(x: cx, y: cy)) { yBot = cy } else { break }
            }
            let chordH = max(12.0, yBot - yTop)
            let cy = (yTop + yBot) * 0.5

            for wf in [CGFloat(0.94), 0.86, 0.78, 0.70] {
                for hf in [CGFloat(0.92), 0.82, 0.72, 0.62] {
                    let rw = max(14.0, chordW * wf)
                    let rh = max(14.0, chordH * hf)
                    let cand = CGRect(x: cx - rw * 0.5, y: cy - rh * 0.5, width: rw, height: rh)
                    if boundsInsidePath(cand, path: path) {
                        let area = rw * rh
                        if area > bestArea {
                            bestArea = area
                            bestRect = cand
                        }
                    }
                }
            }
        }

        if let bestRect { return bestRect }
        let safeW = max(16.0, br.width * 0.75)
        let safeH = max(16.0, br.height * 0.75)
        return CGRect(x: br.midX - safeW * 0.5, y: br.midY - safeH * 0.5, width: safeW, height: safeH)
    }

    private func hyphenateLongWords(text: String, fontSize: CGFloat, maxW: CGFloat) -> String {
        let attrs: [NSAttributedString.Key: Any] = [.font: makeFont(size: fontSize)]
        let advance = { (s: String) -> CGFloat in
            (s as NSString).size(withAttributes: attrs).width
        }
        return text.split(separator: "\n", omittingEmptySubsequences: false).map { rawLine in
            rawLine.split(separator: " ").map { wordSub -> String in
                let word = String(wordSub)
                if word.isEmpty || advance(word) <= maxW || word.count < 4 {
                    return word
                }
                var chunks: [String] = []
                var rest = word
                while !rest.isEmpty && advance(rest) > maxW && rest.count >= 4 {
                    let chars = Array(rest)
                    var bestCut = 2
                    for k in 2..<(chars.count - 1) {
                        if advance(String(chars[0..<k]) + "-") <= maxW {
                            bestCut = k
                        } else {
                            break
                        }
                    }
                    let cut = max(2, min(bestCut, chars.count - 2))
                    chunks.append(String(chars[0..<cut]) + "-")
                    rest = String(chars[cut...])
                }
                if !rest.isEmpty { chunks.append(rest) }
                return chunks.joined(separator: "\n")
            }.joined(separator: " ")
        }.joined(separator: "\n")
    }

    private func fitFont(text: String, box: CGRect, path: CGPath?) -> (CGFloat, String) {
        let low = max(6, minFontSize)
        let bubbleCap = max(12, Int((sqrt(max(1.0, Double(box.width * box.height))) * 0.21).rounded()))
        let high = max(low, min(maxFontSize, bubbleCap))

        // Pass A: Whole-word wrap
        for sz in stride(from: high, through: low, by: -1) {
            let fSize = CGFloat(sz)
            let attrs = makeAttributes(fontSize: fSize, color: .black)
            let fontAttrs: [NSAttributedString.Key: Any] = [.font: makeFont(size: fSize)]
            let wordsOk = text.split(whereSeparator: { $0.isWhitespace }).allSatisfy { w in
                (String(w) as NSString).size(withAttributes: fontAttrs).width <= box.width - 2
            }
            if !wordsOk { continue }

            let measured = (text as NSString).boundingRect(
                with: NSSize(width: max(4, box.width - 2), height: CGFloat.greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: attrs
            )
            let centered = CGRect(
                x: box.midX - measured.width * 0.5,
                y: box.midY - measured.height * 0.5,
                width: measured.width,
                height: measured.height
            )
            if measured.width <= box.width - 2 && measured.height <= box.height - 2 {
                if path == nil || boundsInsidePath(centered, path: path!) {
                    return (fSize, text)
                }
            }
        }

        // Pass B: Hyphenate overly long single words
        for sz in stride(from: high, through: low, by: -1) {
            let fSize = CGFloat(sz)
            let hyph = hyphenateLongWords(text: text, fontSize: fSize, maxW: max(8, box.width - 4))
            let attrs = makeAttributes(fontSize: fSize, color: .black)
            let measured = (hyph as NSString).boundingRect(
                with: NSSize(width: max(4, box.width - 2), height: CGFloat.greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: attrs
            )
            let centered = CGRect(
                x: box.midX - measured.width * 0.5,
                y: box.midY - measured.height * 0.5,
                width: measured.width,
                height: measured.height
            )
            if measured.width <= box.width - 2 && measured.height <= box.height - 2 {
                if path == nil || boundsInsidePath(centered, path: path!) {
                    return (fSize, hyph)
                }
            }
        }

        let fallbackHyph = hyphenateLongWords(
            text: text,
            fontSize: CGFloat(low),
            maxW: max(8, box.width - 4)
        )
        return (CGFloat(low), fallbackHyph)
    }
}
