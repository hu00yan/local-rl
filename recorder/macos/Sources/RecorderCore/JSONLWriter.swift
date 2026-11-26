import Foundation

public final class JSONLWriter {
    private let handle: FileHandle
    private let encoder: JSONEncoder
    private let lock = NSLock()
    public let path: String

    public init(path: String) throws {
        self.path = path
        let fm = FileManager.default
        try fm.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true,
                               attributes: [.posixPermissions: 0o700])
        if !fm.fileExists(atPath: path) {
            _ = fm.createFile(atPath: path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        guard let h = FileHandle(forWritingAtPath: path) else {
            throw NSError(domain: "JSONLWriter", code: 1, userInfo: [NSLocalizedDescriptionKey: "cannot open \(path)"])
        }
        handle = h
        handle.seekToEndOfFile()
        encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    }

    public func write(_ ev: RecorderEvent) {
        guard var data = try? encoder.encode(ev) else { return }
        data.append(0x0A)
        lock.lock(); defer { lock.unlock() }
        handle.write(data)
    }

    public func close() {
        lock.lock(); defer { lock.unlock() }
        handle.synchronizeFile()
        handle.closeFile()
    }
}

/// Reads ~/.local-rl/consent.json (same file as the Python side) and checks sources.macos_recorder.
public enum Consent {
    public static func granted(path: String = NSString(string: "~/.local-rl/consent.json").expandingTildeInPath) -> Bool {
        guard let d = FileManager.default.contents(atPath: path),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              j["granted_at"] is NSNumber,
              let s = j["sources"] as? [String: Any], (s["macos_recorder"] as? Bool) == true else { return false }
        return true
    }
}
