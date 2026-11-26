namespace LocalRlRecorder;

/// <summary>Password boxes (UIA IsPassword / ControlType) and known password-manager apps.</summary>
static class Redaction
{
    public static readonly HashSet<string> ExcludedNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "1Password", "Bitwarden", "KeePass", "KeePassXC", "KeePassX", "LastPass", "Dashlane",
        "Enpass", "Proton Pass", "Windows Security", "Credential Manager",
    };
    public static readonly HashSet<string> ExcludedExe = new(StringComparer.OrdinalIgnoreCase)
    {
        "1password.exe", "bitwarden.exe", "keepass.exe", "keepassxc.exe", "lastpass.exe",
        "dashlane.exe", "enpass.exe", "proton-pass.exe",
    };

    public static bool IsExcluded(string? name, string? exe)
    {
        if (name != null && ExcludedNames.Contains(name.Trim())) return true;
        if (exe != null && ExcludedExe.Contains(Path.GetFileName(exe))) return true;
        return false;
    }

    public static string? Clean(string? s, int max = 200)
    {
        if (string.IsNullOrEmpty(s)) return s;
        if (s.Length > max) s = s[..max] + "…";
        s = System.Text.RegularExpressions.Regex.Replace(s, @"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}", "[REDACTED:github_token]");
        s = System.Text.RegularExpressions.Regex.Replace(s, @"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}", "[REDACTED:openai_key]");
        s = System.Text.RegularExpressions.Regex.Replace(s, @"(?:AKIA|ASIA)[0-9A-Z]{16}", "[REDACTED:aws_access_key]");
        s = System.Text.RegularExpressions.Regex.Replace(s, @"AIza[0-9A-Za-z_\-]{35}", "[REDACTED:google_api_key]");
        s = System.Text.RegularExpressions.Regex.Replace(s, @"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}", "[REDACTED:jwt]");
        return s;
    }
}
