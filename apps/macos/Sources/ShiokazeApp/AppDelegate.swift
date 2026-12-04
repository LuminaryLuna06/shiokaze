import AppKit
import Foundation

final class AppDelegate: NSObject, NSApplicationDelegate, @unchecked Sendable {
    private var settings = CoreBridge.loadSettings()
    private let bridge = CoreBridge()
    private let workerQueue = DispatchQueue(label: "com.shiokaze.engine", qos: .userInitiated)

    private var controlWindow: ControlWindowController!
    private var overlay: BubbleOverlayController!
    private var picker: RegionPickerController!
    private let hotkeys = GlobalHotkeys()
    private var statusItem: NSStatusItem?

    private var busy = false
    private var liveActive = false
    private var pendingSettle = false
    private var liveCheckInFlight = false
    private var liveTimer: Timer?
    private var fontFamily = "Roboto"
    private var fetchUserInitiated = false
    private var fetchTargetUrl = ""

    func applicationDidFinishLaunching(_ notification: Notification) {
        fontFamily = FontLoader.registerBundledFonts(preferred: settings.font_family)
        settings.font_family = fontFamily

        overlay = BubbleOverlayController(
            fontFamily: fontFamily,
            minFontSize: Int(settings.min_font_size),
            maxFontSize: Int(settings.max_font_size),
            hideOnHover: settings.hide_bubble_on_hover
        )
        overlay.setHideFromCapture(settings.hide_from_capture)

        picker = RegionPickerController()
        picker.onPicked = { [weak self] region in
            self?.handleRegionPicked(region)
        }

        controlWindow = ControlWindowController(settings: settings, fontName: fontFamily)
        wireControlWindow()
        setupTrayIcon()
        setupHotkeys()

        controlWindow.showAndFocus()

        workerQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.bridge.initialize()
                DispatchQueue.main.async {
                    self.controlWindow.setStatus("Ready on MLX + CoreML • Font: \(self.fontFamily)")
                }
            } catch {
                DispatchQueue.main.async {
                    self.controlWindow.setStatus("Model load error: \(error.localizedDescription)")
                }
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        liveTimer?.invalidate()
        hotkeys.stop()
        bridge.destroy()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    private func wireControlWindow() {
        controlWindow.onTranslate = { [weak self] in self?.triggerSnapshot() }
        controlWindow.onToggleLive = { [weak self] in self?.toggleLiveWatch() }
        controlWindow.onPickRegion = { [weak self] in self?.picker.begin() }
        controlWindow.onClearRegion = { [weak self] in self?.handleRegionPicked(nil) }
        controlWindow.onToggleHideOverlay = { [weak self] in self?.toggleOverlayHidden() }
        controlWindow.onClearOverlay = { [weak self] in self?.clearOverlay() }
        controlWindow.onResetHistory = { [weak self] in self?.resetHistory() }

        controlWindow.onSettingsChanged = { [weak self] updated, contextChanged in
            guard let self else { return }
            self.settings = updated
            CoreBridge.saveSettings(updated)
            self.overlay.hideOnHover = updated.hide_bubble_on_hover
            self.overlay.setHideFromCapture(updated.hide_from_capture)
            if contextChanged {
                let count = self.bridge.resetHistory()
                self.controlWindow.setHistoryCount(count)
            }
        }

        controlWindow.onFetchModels = { [weak self] url, key in
            guard let self else { return }
            self.fetchUserInitiated = true
            self.fetchTargetUrl = normalizeLlamaCppBaseUrl(url)
            self.controlWindow.setStatus("Fetching models from llama.cpp server...")
            DispatchQueue.global(qos: .userInitiated).async {
                let models = CoreBridge.fetchLlamaCppModels(baseUrl: url, apiKey: key)
                DispatchQueue.main.async {
                    self.controlWindow.applyFetchedModels(
                        models,
                        userInitiated: self.fetchUserInitiated,
                        url: self.fetchTargetUrl.isEmpty ? url : self.fetchTargetUrl
                    )
                }
            }
        }
    }

    private func setupHotkeys() {
        hotkeys.onSnapshot = { [weak self] in self?.triggerSnapshot() }
        hotkeys.onToggleLive = { [weak self] in self?.toggleLiveWatch() }
        hotkeys.onToggleHide = { [weak self] in self?.toggleOverlayHidden() }
        hotkeys.onPickRegion = { [weak self] in self?.picker.begin() }
        hotkeys.start()
    }

    private func setupTrayIcon() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        item.button?.image = AppIcon.makeTrayIcon(size: 18)
        let menu = NSMenu()
        menu.addItem(withTitle: "Show Control Bar", action: #selector(menuShowControl), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Translate Screen  ⌃⌥Q", action: #selector(menuSnapshot), keyEquivalent: "")
        menu.addItem(withTitle: "Toggle Live Watch  ⌃⌥L", action: #selector(menuLive), keyEquivalent: "")
        menu.addItem(withTitle: "Pick Capture Region  ⌃⌥R", action: #selector(menuPickRegion), keyEquivalent: "")
        menu.addItem(withTitle: "Hide / Show Overlay  ⌃⌥H", action: #selector(menuToggleHide), keyEquivalent: "")
        menu.addItem(withTitle: "Clear Overlay", action: #selector(menuClearOverlay), keyEquivalent: "")
        menu.addItem(withTitle: "Reset History", action: #selector(menuResetHistory), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Shiokaze", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        for mi in menu.items where mi.action != #selector(NSApplication.terminate(_:)) {
            mi.target = self
        }
        item.menu = menu
        statusItem = item
    }

    @objc private func menuShowControl() { controlWindow.showAndFocus() }
    @objc private func menuSnapshot() { triggerSnapshot() }
    @objc private func menuLive() { toggleLiveWatch() }
    @objc private func menuPickRegion() { picker.begin() }
    @objc private func menuToggleHide() { toggleOverlayHidden() }
    @objc private func menuClearOverlay() { clearOverlay() }
    @objc private func menuResetHistory() { resetHistory() }

    private func handleRegionPicked(_ region: [Int32]?) {
        let changed = (settings.region != region)
        settings.region = region
        CoreBridge.saveSettings(settings)
        controlWindow.updateSettings(settings)
        bridge.resetLiveBaseline()
        if changed {
            let count = bridge.resetHistory()
            controlWindow.setHistoryCount(count)
        }
        if liveActive {
            triggerSnapshot()
        }
    }

    private func resetHistory() {
        let count = bridge.resetHistory()
        controlWindow.setHistoryCount(count)
        controlWindow.setStatus("Dialogue history cleared.")
    }

    private func clearOverlay() {
        overlay.clearItems()
        controlWindow.setStatus("Overlay cleared.")
    }

    private func toggleOverlayHidden() {
        let next = !overlay.hiddenByUser
        overlay.setSuppressed(next)
        controlWindow.setOverlayHidden(next)
    }

    private func toggleLiveWatch() {
        liveActive.toggle()
        controlWindow.setLiveActive(liveActive)
        if liveActive {
            bridge.resetLiveBaseline()
            pendingSettle = false
            liveCheckInFlight = false
            let interval = max(0.25, Double(settings.live_interval_ms) / 1000.0)
            liveTimer = Timer.scheduledTimer(withTimeInterval: interval, repeats: true) { [weak self] _ in
                self?.onLiveTick()
            }
            triggerSnapshot()
        } else {
            liveTimer?.invalidate()
            liveTimer = nil
            liveCheckInFlight = false
            controlWindow.setStatus("Live watch stopped.")
        }
    }

    private func onLiveTick() {
        guard liveActive, !busy, !liveCheckInFlight, bridge.isReady else { return }
        liveCheckInFlight = true
        let regionSnap = settings.region
        let settingsSnap = settings
        Task {
            do {
                let frame = try await ScreenCapture.capture(region: regionSnap)
                self.workerQueue.async { [weak self] in
                    guard let self else { return }
                    let check = self.bridge.checkLiveFrame(frame, settings: settingsSnap)
                    DispatchQueue.main.async {
                        self.liveCheckInFlight = false
                        guard self.liveActive, !self.busy else { return }
                        switch check {
                        case .unchanged:
                            if self.pendingSettle {
                                self.pendingSettle = false
                                self.triggerSnapshot()
                            }
                        case .cacheHit(let items, let status):
                            self.pendingSettle = false
                            self.overlay.setItems(items)
                            self.controlWindow.setStatus(status)
                        case .changed:
                            if !self.overlay.items.isEmpty {
                                self.overlay.clearItems()
                            }
                            self.pendingSettle = true
                        }
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.liveCheckInFlight = false
                    self.controlWindow.setStatus("Capture error: \(error.localizedDescription)")
                }
            }
        }
    }

    private func triggerSnapshot() {
        guard !busy else { return }
        guard bridge.isReady else {
            controlWindow.setStatus("Engine is still warming up—try again in a moment.")
            return
        }
        busy = true
        controlWindow.setBusy(true)
        controlWindow.setStatus("Capturing & checking page cache...")

        let settingsSnap = settings
        Task {
            do {
                let frame = try await ScreenCapture.capture(region: settingsSnap.region)
                self.workerQueue.async { [weak self] in
                    guard let self else { return }
                    self.bridge.processFrame(frame, settings: settingsSnap) { ev in
                        DispatchQueue.main.async {
                            switch ev {
                            case .status(let msg):
                                self.controlWindow.setStatus(msg)
                            case .bubbles(let items, let status):
                                self.overlay.setItems(items)
                                self.controlWindow.setStatus(status)
                            case .historyCount(let count):
                                self.controlWindow.setHistoryCount(count)
                            case .error(let msg):
                                self.controlWindow.setStatus("Error: \(msg)")
                            }
                        }
                    }
                    DispatchQueue.main.async {
                        self.busy = false
                        self.controlWindow.setBusy(false)
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.busy = false
                    self.controlWindow.setBusy(false)
                    self.controlWindow.setStatus("Capture error: \(error.localizedDescription)")
                }
            }
        }
    }
}
