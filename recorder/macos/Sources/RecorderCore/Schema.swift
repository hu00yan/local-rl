import Foundation

/// Mirrors local_rl/schema.py `Event` (schema_version 0.1.0). Unknown keys go into `extra`.
public let schemaVersion = "0.1.0"

public enum JSONValue: Codable, Equatable {
    case string(String), int(Int), double(Double), bool(Bool), array([JSONValue]), object([String: JSONValue]), null

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .string(let v): try c.encode(v)
        case .int(let v): try c.encode(v)
        case .double(let v): try c.encode(v)
        case .bool(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        case .null: try c.encodeNil()
        }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int.self) { self = .int(v) }
        else if let v = try? c.decode(Double.self) { self = .double(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONValue].self) { self = .array(v) }
        else { self = .object(try c.decode([String: JSONValue].self)) }
    }
}

public struct RecorderEvent: Codable {
    public var source = "macos_recorder"
    public var actor = "user"
    public var kind = "ui"
    public var ts: Double
    public var session_id: String
    public var text: String?
    public var extra: [String: JSONValue]
    public var id: String = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
    public var schema_version = schemaVersion

    public init(type: String, ts: Double = Date().timeIntervalSince1970, session: String, text: String? = nil,
                actor: String = "user", kind: String = "ui", extra: [String: JSONValue] = [:]) {
        self.ts = ts
        self.session_id = session
        self.text = text
        self.actor = actor
        self.kind = kind
        var e = extra
        e["type"] = .string(type)
        self.extra = e
    }
}
