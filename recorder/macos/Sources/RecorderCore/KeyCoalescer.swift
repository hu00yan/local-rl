import Foundation

/// Turns individual keystrokes into higher-level `type_text` / `shortcut` events, which are a far better
/// action space for learning than raw key codes. Flushes on pause, focus change, or a non-text key.
public final class KeyCoalescer {
    public var pauseSeconds: Double
    private var buffer = ""
    private var startTs: Double?
    private var lastTs: Double = 0
    private var redactedCount = 0

    public init(pauseSeconds: Double = 1.5) { self.pauseSeconds = pauseSeconds }

    public enum Output: Equatable {
        case typed(text: String, start: Double, end: Double)
        case redacted(count: Int, start: Double, end: Double)
        case shortcut(String, ts: Double)
        case special(String, ts: Double)
    }

    /// - Parameters:
    ///   - chars: printable characters produced by the key (nil for special keys)
    ///   - modifiers: e.g. ["cmd","shift"]; cmd/ctrl/opt combos become shortcuts
    ///   - secure: true if the focused element is secure or the app is excluded
    public func key(chars: String?, keyName: String, modifiers: [String], ts: Double, secure: Bool) -> [Output] {
        var out: [Output] = []
        if ts - lastTs > pauseSeconds { out += flush() }
        lastTs = ts
        let isCombo = modifiers.contains { $0 == "cmd" || $0 == "ctrl" || $0 == "opt" }
        if secure {
            if !buffer.isEmpty { out += flush() }
            if startTs == nil { startTs = ts }
            redactedCount += 1
            return out
        }
        if redactedCount > 0 { out += flush() }
        if isCombo {
            out += flush()
            out.append(.shortcut((modifiers + [keyName]).joined(separator: "+"), ts: ts))
        } else if let c = chars, !c.isEmpty, c.unicodeScalars.allSatisfy({ !CharacterSet.controlCharacters.contains($0) }) {
            if startTs == nil { startTs = ts }
            buffer += c
        } else if keyName == "delete", !buffer.isEmpty {
            buffer.removeLast()
        } else {
            out += flush()
            out.append(.special(keyName, ts: ts))
        }
        return out
    }

    /// Called periodically so a pause in typing is emitted even if no further key arrives.
    public func flushIfIdle(now: Double) -> [Output] {
        (startTs != nil && now - lastTs > pauseSeconds) ? flush() : []
    }

    public func flush() -> [Output] {
        defer { buffer = ""; startTs = nil; redactedCount = 0 }
        guard let s = startTs else { return [] }
        if redactedCount > 0 { return [.redacted(count: redactedCount, start: s, end: lastTs)] }
        return buffer.isEmpty ? [] : [.typed(text: buffer, start: s, end: lastTs)]
    }
}
