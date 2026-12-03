import AppKit

final class GlobalHotkeys {
    var onSnapshot: (() -> Void)?
    var onToggleLive: (() -> Void)?
    var onToggleHide: (() -> Void)?
    var onPickRegion: (() -> Void)?

    private var globalMonitor: Any?
    private var localMonitor: Any?

    func start() {
        stop()
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            self?.handleEvent(event)
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if self?.handleEvent(event) == true {
                return nil
            }
            return event
        }
    }

    func stop() {
        if let globalMonitor {
            NSEvent.removeMonitor(globalMonitor)
            self.globalMonitor = nil
        }
        if let localMonitor {
            NSEvent.removeMonitor(localMonitor)
            self.localMonitor = nil
        }
    }

    @discardableResult
    private func handleEvent(_ event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        guard flags.contains([.control, .option]) else { return false }

        switch event.keyCode {
        case 12: // Q
            DispatchQueue.main.async { self.onSnapshot?() }
            return true
        case 37: // L
            DispatchQueue.main.async { self.onToggleLive?() }
            return true
        case 4: // H
            DispatchQueue.main.async { self.onToggleHide?() }
            return true
        case 15: // R
            DispatchQueue.main.async { self.onPickRegion?() }
            return true
        default:
            return false
        }
    }
}
