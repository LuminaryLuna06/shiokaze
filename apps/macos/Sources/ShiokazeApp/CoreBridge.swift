import CShiokaze
import Foundation

final class CoreBridge: @unchecked Sendable {
    private var handle: OpaquePointer?
    private let lock = NSLock()

    static func loadSettings() -> ShiokazeSettings {
        guard let ptr = shiokaze_load_settings_json() else {
            return ShiokazeSettings()
        }
        defer { shiokaze_free_string(ptr) }
        let json = String(cString: ptr)
        guard let data = json.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(ShiokazeSettings.self, from: data)
        else {
            return ShiokazeSettings()
        }
        return decoded
    }

    static func saveSettings(_ settings: ShiokazeSettings) {
        guard let data = try? JSONEncoder().encode(settings),
              let json = String(data: data, encoding: .utf8)
        else { return }
        _ = json.withCString { shiokaze_save_settings_json($0) }
    }

    static func fetchLlamaCppModels(baseUrl: String, apiKey: String) -> [String] {
        let ptr: UnsafeMutablePointer<CChar>? = baseUrl.withCString { urlPtr in
            apiKey.withCString { keyPtr in
                shiokaze_fetch_llamacpp_models_json(urlPtr, keyPtr)
            }
        }
        guard let ptr else { return [] }
        defer { shiokaze_free_string(ptr) }
        let json = String(cString: ptr)
        guard let data = json.data(using: .utf8),
              let models = try? JSONDecoder().decode([String].self, from: data)
        else { return [] }
        return models
    }

    func initialize(onnxDir: String? = nil, ocrDir: String? = nil, cacheDir: String? = nil) throws {
        lock.lock()
        defer { lock.unlock() }
        if handle != nil { return }

        var errPtr: UnsafeMutablePointer<CChar>? = nil
        let created: OpaquePointer? = withOptionalCString(onnxDir) { onnxP in
            withOptionalCString(ocrDir) { ocrP in
                withOptionalCString(cacheDir) { cacheP in
                    shiokaze_engine_create(onnxP, ocrP, cacheP, &errPtr)
                }
            }
        }
        if let errPtr {
            let msg = String(cString: errPtr)
            shiokaze_free_string(errPtr)
            if created == nil {
                throw NSError(
                    domain: "ShiokazeCore",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: msg]
                )
            }
        }
        guard let created else {
            throw NSError(
                domain: "ShiokazeCore",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Failed creating Shiokaze native engine."]
            )
        }
        handle = created
    }

    deinit {
        destroy()
    }

    func destroy() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h {
            shiokaze_engine_destroy(h)
        }
    }

    var isReady: Bool {
        lock.lock()
        defer { lock.unlock() }
        return handle != nil
    }

    func cancelActive() {
        lock.lock()
        let h = handle
        lock.unlock()
        if let h {
            shiokaze_engine_cancel(h)
        }
    }

    @discardableResult
    func resetHistory() -> Int {
        lock.lock()
        let h = handle
        lock.unlock()
        guard let h else { return 0 }
        return Int(shiokaze_engine_reset_history(h))
    }

    func clearCache() {
        lock.lock()
        let h = handle
        lock.unlock()
        if let h {
            shiokaze_engine_clear_cache(h)
        }
    }

    func resetLiveBaseline() {
        lock.lock()
        let h = handle
        lock.unlock()
        if let h {
            shiokaze_engine_reset_live_baseline(h)
        }
    }

    func checkLiveFrame(_ frame: CapturedFrame, settings: ShiokazeSettings) -> LiveCheckResult {
        lock.lock()
        let h = handle
        lock.unlock()
        guard let h,
              let jsonData = try? JSONEncoder().encode(settings),
              let settingsJson = String(data: jsonData, encoding: .utf8)
        else { return .unchanged }

        let ptr: UnsafeMutablePointer<CChar>? = frame.bytes.withUnsafeBufferPointer { buf in
            settingsJson.withCString { sPtr in
                shiokaze_engine_check_live_frame(
                    h,
                    buf.baseAddress,
                    frame.width,
                    frame.height,
                    frame.bytesPerRow,
                    1,
                    frame.originX,
                    frame.originY,
                    sPtr
                )
            }
        }
        guard let ptr else { return .unchanged }
        defer { shiokaze_free_string(ptr) }
        let raw = String(cString: ptr)
        guard let data = raw.data(using: .utf8),
              let res = try? JSONDecoder().decode(LiveCheckResult.self, from: data)
        else { return .unchanged }
        return res
    }

    func processFrame(
        _ frame: CapturedFrame,
        settings: ShiokazeSettings,
        onEvent: @escaping (EngineEvent) -> Void
    ) {
        lock.lock()
        let h = handle
        lock.unlock()
        guard let h else {
            onEvent(.error(message: "Native engine is still loading."))
            return
        }
        guard let jsonData = try? JSONEncoder().encode(settings),
              let settingsJson = String(data: jsonData, encoding: .utf8)
        else {
            onEvent(.error(message: "Failed encoding settings."))
            return
        }

        final class CallbackBox {
            let fn: (EngineEvent) -> Void
            init(_ fn: @escaping (EngineEvent) -> Void) { self.fn = fn }
        }
        let box = CallbackBox(onEvent)
        let unmanaged = Unmanaged.passRetained(box)
        defer { unmanaged.release() }

        let cb: ShiokazeEventCallback = { cStr, userData in
            guard let cStr, let userData else { return }
            let box = Unmanaged<CallbackBox>.fromOpaque(userData).takeUnretainedValue()
            let json = String(cString: cStr)
            if let data = json.data(using: .utf8),
               let ev = try? JSONDecoder().decode(EngineEvent.self, from: data)
            {
                box.fn(ev)
            }
        }

        _ = frame.bytes.withUnsafeBufferPointer { buf in
            settingsJson.withCString { sPtr in
                shiokaze_engine_process_frame(
                    h,
                    buf.baseAddress,
                    frame.width,
                    frame.height,
                    frame.bytesPerRow,
                    1,
                    frame.originX,
                    frame.originY,
                    frame.logicalW,
                    frame.logicalH,
                    sPtr,
                    cb,
                    unmanaged.toOpaque()
                )
            }
        }
    }

    func selfTestImage(path: String) throws -> String {
        lock.lock()
        let h = handle
        lock.unlock()
        guard let h else {
            throw NSError(
                domain: "ShiokazeCore",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Engine not initialized"]
            )
        }
        var summaryPtr: UnsafeMutablePointer<CChar>? = nil
        let rc = path.withCString { pPtr in
            shiokaze_engine_self_test_image(h, pPtr, &summaryPtr)
        }
        let msg: String
        if let summaryPtr {
            msg = String(cString: summaryPtr)
            shiokaze_free_string(summaryPtr)
        } else {
            msg = "rc=\(rc)"
        }
        if rc != 0 {
            throw NSError(
                domain: "ShiokazeCore",
                code: Int(rc),
                userInfo: [NSLocalizedDescriptionKey: msg]
            )
        }
        return msg
    }
}

private func withOptionalCString<R>(_ value: String?, _ body: (UnsafePointer<CChar>?) -> R) -> R {
    if let value {
        return value.withCString { body($0) }
    } else {
        return body(nil)
    }
}
