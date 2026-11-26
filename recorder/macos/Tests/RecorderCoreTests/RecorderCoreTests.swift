import XCTest
@testable import RecorderCore

final class RecorderCoreTests: XCTestCase {
    func testCoalescesTyping() {
        let k = KeyCoalescer(pauseSeconds: 1.0)
        var out: [KeyCoalescer.Output] = []
        for (i, c) in "hellp".enumerated() { out += k.key(chars: String(c), keyName: String(c), modifiers: [], ts: Double(i) * 0.1, secure: false) }
        out += k.key(chars: nil, keyName: "delete", modifiers: [], ts: 0.6, secure: false)
        out += k.key(chars: "o", keyName: "o", modifiers: [], ts: 0.7, secure: false)
        out += k.key(chars: "s", keyName: "s", modifiers: ["cmd"], ts: 0.8, secure: false)
        XCTAssertEqual(out, [.typed(text: "hello", start: 0, end: 0.8), .shortcut("cmd+s", ts: 0.8)])
    }

    func testSecureNeverLeaksText() {
        let k = KeyCoalescer()
        var out: [KeyCoalescer.Output] = []
        for c in "hunter2" { out += k.key(chars: String(c), keyName: String(c), modifiers: [], ts: 1, secure: true) }
        out += k.flush()
        XCTAssertEqual(out, [.redacted(count: 7, start: 1, end: 1)])
    }

    func testPolicy() {
        let p = RedactionPolicy()
        XCTAssertTrue(p.isExcludedApp(bundleID: "com.1password.1password", name: nil))
        XCTAssertTrue(p.isSecure(role: "AXSecureTextField", subrole: nil))
        XCTAssertTrue(p.isSecure(role: "AXTextField", subrole: "AXSecureTextField"))
        XCTAssertEqual(p.clean("key ghp_" + String(repeating: "a", count: 36)), "key [REDACTED:github_token]")
    }

    func testEventEncodes() throws {
        let tmp = NSTemporaryDirectory() + "rec-\(UUID().uuidString).jsonl"
        let w = try JSONLWriter(path: tmp)
        w.write(RecorderEvent(type: "app_activated", session: "s", text: "Terminal", extra: ["bundle_id": .string("com.apple.Terminal")]))
        w.close()
        let line = try String(contentsOfFile: tmp, encoding: .utf8)
        XCTAssertTrue(line.contains("\"source\":\"macos_recorder\""))
        XCTAssertTrue(line.contains("\"type\":\"app_activated\""))
    }
}
