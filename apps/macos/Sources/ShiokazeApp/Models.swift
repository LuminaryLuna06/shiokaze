import Foundation

let DEFAULT_LLAMACPP_BASE_URL = "https://conv.shore-keeper.com"

let CLAUDE_MODELS = [
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-haiku-4-5",
    "claude-sonnet-5-5",
]

let GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
]

let THINKING_EFFORTS: [(label: String, value: String)] = [
    ("Low", "low"),
    ("Medium", "medium"),
    ("High", "high"),
    ("Max", "max"),
]

struct ShiokazeSettings: Codable, Equatable {
    var provider: String = "claude"
    var anthropic_api_key: String = ""
    var gemini_api_key: String = ""
    var llamacpp_api_key: String = ""
    var llamacpp_base_url: String = DEFAULT_LLAMACPP_BASE_URL
    var claude_model: String = "claude-sonnet-4-6"
    var gemini_model: String = "gemini-2.5-flash"
    var llamacpp_model: String = ""
    var thinking_enabled: Bool = false
    var thinking_effort: String = "medium"
    var temperature_enabled: Bool = false
    var temperature: Double = 0.2
    var live_interval_ms: UInt32 = 750
    var bubble_confidence: Float = 0.30
    var hide_from_capture: Bool = true
    var always_on_top: Bool = true
    var hide_bubble_on_hover: Bool = true
    var split_two_page_spread: Bool = true
    var translation_context: String = ""
    var region: [Int32]? = nil
    var font_family: String = "Roboto"
    var min_font_size: Int32 = 6
    var max_font_size: Int32 = 28
}

struct OverlayBubble: Decodable {
    let x: Float
    let y: Float
    let w: Float
    let h: Float
    let bg_rgb: [UInt8]
    let fg_rgb: [UInt8]
    let text: String
    let jp_text: String
    let is_free_text: Bool
    let polygon: [[Float]]?
}

enum EngineEvent: Decodable {
    case status(message: String)
    case bubbles(items: [OverlayBubble], status: String)
    case historyCount(count: Int)
    case error(message: String)

    enum CodingKeys: String, CodingKey {
        case type, message, items, status, count
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .type)
        switch kind {
        case "status":
            self = .status(message: try c.decode(String.self, forKey: .message))
        case "bubbles":
            let items = try c.decode([OverlayBubble].self, forKey: .items)
            let status = try c.decode(String.self, forKey: .status)
            self = .bubbles(items: items, status: status)
        case "history_count":
            self = .historyCount(count: try c.decode(Int.self, forKey: .count))
        case "error":
            self = .error(message: try c.decode(String.self, forKey: .message))
        default:
            self = .status(message: "")
        }
    }
}

enum LiveCheckResult: Decodable {
    case unchanged
    case changed
    case cacheHit(items: [OverlayBubble], status: String)

    enum CodingKeys: String, CodingKey {
        case kind, items, status
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "cache_hit":
            self = .cacheHit(
                items: try c.decode([OverlayBubble].self, forKey: .items),
                status: try c.decode(String.self, forKey: .status)
            )
        case "changed":
            self = .changed
        default:
            self = .unchanged
        }
    }
}

func supportsTemperature(provider: String, model: String) -> Bool {
    let m = model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return !(provider == "gemini" && m.contains("hydrogen"))
}

func normalizeLlamaCppBaseUrl(_ baseUrl: String) -> String {
    var cleaned = baseUrl.trimmingCharacters(in: .whitespacesAndNewlines)
    while cleaned.hasSuffix("/") {
        cleaned.removeLast()
    }
    for suffix in ["/v1/chat/completions", "/v1/models", "/v1"] {
        if cleaned.hasSuffix(suffix) {
            cleaned.removeLast(suffix.count)
            break
        }
    }
    while cleaned.hasSuffix("/") {
        cleaned.removeLast()
    }
    return cleaned
}
