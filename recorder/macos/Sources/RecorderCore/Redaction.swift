import Foundation

/// Default-deny privacy policy for the recorder.
public struct RedactionPolicy {
    /// Password managers and credential UIs: no keystrokes, no AX values, no screenshots.
    public var excludedBundleIDs: Set<String> = [
        "com.1password.1password", "com.agilebits.onepassword7", "com.agilebits.onepassword-osx",
        "com.bitwarden.desktop", "org.keepassxc.keepassxc", "com.apple.keychainaccess", "com.apple.Passwords",
        "com.lastpass.LastPass", "com.dashlane.dashlanephonefinal", "com.dashlane.Dashlane", "in.sinew.Enpass-Desktop",
        "com.apple.systempreferences.password",
    ]
    public var excludedAppNames: Set<String> = ["1Password", "Bitwarden", "KeePassXC", "Keychain Access", "Passwords",
                                                "LastPass", "Dashlane", "Enpass"]
    /// AX roles/subroles whose values and keystrokes are never recorded.
    public var secureRoles: Set<String> = ["AXSecureTextField"]
    public var maxValueChars = 200
    public var recordKeystrokeText = true   // false = only key counts / shortcuts

    public init() {}

    public func isExcludedApp(bundleID: String?, name: String?) -> Bool {
        if let b = bundleID, excludedBundleIDs.contains(b) { return true }
        if let n = name, excludedAppNames.contains(n) { return true }
        return false
    }

    public func isSecure(role: String?, subrole: String?) -> Bool {
        if let r = role, secureRoles.contains(r) { return true }
        if let s = subrole, secureRoles.contains(s) || s == "AXSecureTextField" { return true }
        return false
    }

    /// Truncate + scrub obvious secrets from AX values / titles.
    public func clean(_ s: String?) -> String? {
        guard var s = s, !s.isEmpty else { return s }
        if s.count > maxValueChars { s = String(s.prefix(maxValueChars)) + "…" }
        return SecretScrubber.scrub(s)
    }
}

public enum SecretScrubber {
    static let patterns: [(String, String)] = [
        ("github_token", "(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}"),
        ("openai_key", "sk-(proj-|ant-)?[A-Za-z0-9_\\-]{20,}"),
        ("aws_access_key", "(AKIA|ASIA)[0-9A-Z]{16}"),
        ("google_api_key", "AIza[0-9A-Za-z_\\-]{35}"),
        ("jwt", "eyJ[A-Za-z0-9_\\-]{10,}\\.eyJ[A-Za-z0-9_\\-]{10,}\\.[A-Za-z0-9_\\-]{10,}"),
    ]
    static let compiled: [(String, NSRegularExpression)] = patterns.compactMap { name, p in
        (try? NSRegularExpression(pattern: p)).map { (name, $0) }
    }

    public static func scrub(_ s: String) -> String {
        var out = s
        for (name, re) in compiled {
            let range = NSRange(out.startIndex..., in: out)
            out = re.stringByReplacingMatches(in: out, range: range, withTemplate: "[REDACTED:\(name)]")
        }
        return out
    }
}
