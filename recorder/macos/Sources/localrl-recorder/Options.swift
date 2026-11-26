import Foundation

struct Options {
    var out = NSString(string: "~/.local-rl/recordings").expandingTildeInPath
    var screenshotsEvery: Double? = nil     // opt-in; seconds
    var axDepth = 6
    var axMaxNodes = 400
    var recordText = true
    var iConsent = false
    var checkOnly = false

    static func parse(_ args: [String]) -> Options {
        var o = Options()
        var it = args.dropFirst().makeIterator()
        while let a = it.next() {
            switch a {
            case "--out": if let v = it.next() { o.out = NSString(string: v).expandingTildeInPath }
            case "--screenshots-every": if let v = it.next() { o.screenshotsEvery = Double(v) }
            case "--ax-depth": if let v = it.next(), let n = Int(v) { o.axDepth = n }
            case "--ax-max-nodes": if let v = it.next(), let n = Int(v) { o.axMaxNodes = n }
            case "--no-text": o.recordText = false
            case "--i-consent": o.iConsent = true
            case "--check-permissions": o.checkOnly = true
            case "-h", "--help":
                print("""
                localrl-recorder [--out DIR] [--screenshots-every SEC] [--ax-depth N] [--ax-max-nodes N]
                                 [--no-text] [--i-consent] [--check-permissions]
                Records keyboard/mouse (CGEventTap, listen-only), focused UI element + AX tree snapshots
                (Accessibility API) and app switches (NSWorkspace) to JSONL. No screen recording unless
                --screenshots-every is given. Secure text fields and password managers are redacted.
                Requires consent: ~/.local-rl/consent.json sources.macos_recorder=true, or --i-consent.
                """)
                exit(0)
            default: FileHandle.standardError.write("unknown arg \(a)\n".data(using: .utf8)!)
            }
        }
        return o
    }
}
