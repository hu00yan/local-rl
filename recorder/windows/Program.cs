using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace LocalRlRecorder;

/// <summary>
/// Visible, listen-only Windows recorder. Untested: authored without a Windows machine.
/// Hooks never swallow input (CallNextHookEx is always invoked). No screen recording.
/// </summary>
static class Program
{
    static readonly string DefaultCtrl = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local-rl");
    static bool _paused, _stop;
    static int _events;
    static string _session = "rec-";
    static string _path = "";
    static StreamWriter? _file;
    static readonly object _gate = new();
    static string? _app, _exe;
    static bool _excluded, _secure;
    static Dictionary<string, object?>? _focus;
    static readonly KeyBox Keys = new();
    static string _ctrl = DefaultCtrl;
    static bool _recordText = true;
    static int _axDepth = 6, _axMax = 400;

    static int Main(string[] args)
    {
        string outDir = Path.Combine(DefaultCtrl, "recordings");
        bool iConsent = false, checkOnly = false, noText = false;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--out": outDir = args[++i]; break;
                case "--control-dir": _ctrl = args[++i]; break;
                case "--i-consent": iConsent = true; break;
                case "--check-permissions": checkOnly = true; break;
                case "--no-text": noText = true; break;
                case "--ax-depth": _axDepth = int.Parse(args[++i]); break;
                case "--ax-max-nodes": _axMax = int.Parse(args[++i]); break;
                case "-h" or "--help":
                    Console.WriteLine("""
                        localrl-recorder [--out DIR] [--control-dir DIR] [--i-consent] [--no-text]
                                         [--check-permissions] [--ax-depth N] [--ax-max-nodes N]
                        Listen-only WH_KEYBOARD_LL / WH_MOUSE_LL + UI Automation. No screen recording.
                        Consent: python -m local_rl consent init --grant windows_recorder  OR  --i-consent
                        Stop: Ctrl-C. Pause/resume/stop from another terminal: python -m local_rl record pause|stop
                        Windows may prompt to allow UI Automation / accessibility access.
                        """);
                    return 0;
            }
        }
        _recordText = !noText;
        if (checkOnly)
        {
            Console.WriteLine("Interactive session {0} (console {1})", Process.GetCurrentProcess().SessionId, ConsoleSessionId());
            Console.WriteLine("UI Automation: will be requested when first focusing an element.");
            Console.WriteLine("Hooks: will be installed in the current desktop.");
            Console.WriteLine("consent windows_recorder: {0}", ConsentGranted());
            return 0;
        }
        if (!iConsent && !ConsentGranted())
        {
            Console.Error.WriteLine("No consent. Run `python -m local_rl consent init --grant windows_recorder` or pass --i-consent.");
            return 3;
        }
        if (ConsoleSessionId() is int cons && cons != Process.GetCurrentProcess().SessionId)
        {
            Console.Error.WriteLine("This is not the console session; refusing to record another user's session.");
            return 7;
        }
        Directory.CreateDirectory(_ctrl);
        var pidf = Path.Combine(_ctrl, "recorder.pid");
        if (File.Exists(pidf) && int.TryParse(File.ReadAllText(pidf).Trim(), out var old))
        {
            try { Process.GetProcessById(old); Console.Error.WriteLine("Already running as pid {0}.", old); return 9; }
            catch { }
        }

        _session = "rec-" + DateTime.UtcNow.ToString("yyyy-MM-ddTHH-mm-ssZ");
        Directory.CreateDirectory(outDir);
        _path = Path.Combine(outDir, _session + ".jsonl");
        _file = new StreamWriter(new FileStream(_path, FileMode.Append, FileAccess.Write, FileShare.Read)) { AutoFlush = true };
        try { Process.Start("icacls", $"\"{_path}\" /inheritance:r /grant:r \"%USERNAME%\":F")?.WaitForExit(2000); } catch { }

        using var hooks = new Hooks();
        hooks.OnKey = OnKey;
        hooks.OnClick = OnClick;
        hooks.OnScroll = OnScroll;
        hooks.Start();

        Emit("session_start", extra: new() { ["screenshots"] = false, ["input"] = "wh_ll", ["ui"] = "uia" });
        RefreshUi(force: true);
        WriteStatus("recording");
        Console.WriteLine("Recording this user's session only. Output: {0}", _path);
        Console.WriteLine("Ctrl-C to stop. In another terminal: python -m local_rl record pause|stop");
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; _stop = true; };

        var last = DateTime.UtcNow;
        while (!_stop)
        {
            DrainCmd();
            if (!_paused)
            {
                RefreshUi(force: false);
                foreach (var it in Keys.FlushIfIdle(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0)) EmitKey(it);
            }
            if ((DateTime.UtcNow - last).TotalSeconds >= 2)
            {
                Console.WriteLine("[local-rl recorder] {0}  session={1}  events={2}  file={3}",
                    _paused ? "PAUSED" : "RECORDING", _session, _events, _path);
                WriteStatus(_paused ? "paused" : "recording");
                last = DateTime.UtcNow;
            }
            Thread.Sleep(400);
        }
        foreach (var it in Keys.Flush()) EmitKey(it);
        Emit("session_end", extra: new() { ["events"] = _events });
        _file.Dispose();
        WriteStatus("stopped");
        Console.WriteLine("saved {0}  events={1}", _path, _events);
        return 0;
    }

    static void OnKey(RawKey k)
    {
        if (_paused || k.KeyName is "shift" or "ctrl" or "alt" or "win") return;
        bool combo = k.Modifiers.Any(m => m is "ctrl" or "alt" or "win");
        foreach (var it in Keys.Key(k.Chars, k.KeyName, k.Modifiers, Now(), _secure || _excluded))
            EmitKey(it);
        _ = combo;
    }

    static void OnClick(RawClick c)
    {
        if (_paused) return;
        foreach (var it in Keys.Flush()) EmitKey(it);
        var extra = new Dictionary<string, object?> { ["x"] = c.X, ["y"] = c.Y, ["button"] = c.Button, ["clicks"] = c.Clicks, ["app"] = _app, ["exe"] = _exe };
        extra["target"] = (_secure || _excluded) ? new Dictionary<string, object?> { ["secure"] = true, ["value"] = "[REDACTED:secure]" } : Uia.AtPoint(c.X, c.Y, _excluded) ?? _focus;
        Emit("click", extra: extra);
    }

    static void OnScroll(RawScroll s)
    {
        if (_paused) return;
        Emit("scroll", extra: new() { ["x"] = s.X, ["y"] = s.Y, ["dx"] = s.Dx, ["dy"] = s.Dy, ["app"] = _app });
    }

    static string? _lastWin = null;
    static void RefreshUi(bool force)
    {
        var (title, exe, pid) = Uia.ForegroundApp();
        string? app = string.IsNullOrEmpty(exe) ? title : Path.GetFileNameWithoutExtension(exe);
        _excluded = Redaction.IsExcluded(app, exe);
        _app = app; _exe = exe;
        var desc = Uia.Focused(_excluded);
        _focus = desc;
        _secure = desc is not null && desc.TryGetValue("secure", out var s) && s is true;
        var sig = (app ?? "") + "|" + (title ?? "");
        if (!force && sig == _lastWin) return;
        _lastWin = sig;
        foreach (var it in Keys.Flush()) EmitKey(it);
        Emit("app_activated", text: _excluded ? null : app, extra: new() { ["excluded"] = _excluded, ["app"] = app, ["exe"] = exe, ["pid"] = pid, ["title"] = _excluded ? null : Redaction.Clean(title) });
        if (_excluded) Emit("ui_snapshot", extra: new() { ["redacted"] = true, ["app"] = app });
        else
        {
            var tree = Uia.Snapshot(_axDepth, _axMax, _excluded);
            Emit("ui_snapshot", text: Redaction.Clean(title), extra: new() { ["tree"] = tree, ["app"] = app, ["exe"] = exe });
        }
        if (desc != null) Emit("focus", extra: desc);
    }

    static void EmitKey(KeyItem it)
    {
        if (it.Kind == "type_text")
        {
            string? text = it.Secure ? it.Text : (_recordText ? Redaction.Clean(it.Text) : null);
            var extra = new Dictionary<string, object?> { ["end_ts"] = it.EndTs, ["chars"] = it.Chars, ["app"] = _app };
            if (it.Secure) extra["secure"] = true;
            Emit("type_text", text: text, ts: it.Ts, extra: extra);
        }
        else if (it.Kind == "shortcut")
            Emit("shortcut", text: _excluded ? null : it.Text, ts: it.Ts, extra: new() { ["app"] = _app });
        else
            Emit("key", text: it.Text, ts: it.Ts, extra: new() { ["app"] = _app });
    }

    static void Emit(string type, string? text = null, double? ts = null, Dictionary<string, object?>? extra = null)
    {
        extra ??= new();
        extra["type"] = type;
        extra["os"] = "windows";
        var ev = new Dictionary<string, object?>
        {
            ["source"] = "windows_recorder", ["actor"] = "user", ["kind"] = "ui",
            ["ts"] = ts ?? Now(), ["session_id"] = _session, ["id"] = Guid.NewGuid().ToString("N"),
            ["schema_version"] = "0.1.0", ["extra"] = extra,
        };
        if (text != null) ev["text"] = text;
        var line = JsonSerializer.Serialize(ev, new JsonSerializerOptions { DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull });
        lock (_gate) { _file!.WriteLine(line); _events++; }
    }

    static void WriteStatus(string state)
    {
        Directory.CreateDirectory(_ctrl);
        var obj = new { state, pid = Environment.ProcessId, session_id = _session, path = _path, events = _events, os = "windows" };
        File.WriteAllText(Path.Combine(_ctrl, "recorder.status.json"), JsonSerializer.Serialize(obj, new JsonSerializerOptions { WriteIndented = true }));
        File.WriteAllText(Path.Combine(_ctrl, "recorder.pid"), Environment.ProcessId.ToString());
    }

    static void DrainCmd()
    {
        var f = Path.Combine(_ctrl, "recorder.cmd");
        if (!File.Exists(f)) return;
        string cmd;
        try { cmd = File.ReadAllText(f).Trim().ToLowerInvariant(); File.Delete(f); }
        catch { return; }
        if (cmd == "stop") _stop = true;
        else if (cmd == "pause") SetPaused(true);
        else if (cmd == "resume") SetPaused(false);
    }

    static void SetPaused(bool p)
    {
        if (p == _paused) return;
        if (p) { foreach (var it in Keys.Flush()) EmitKey(it); _paused = true; Emit("session_pause"); Console.WriteLine("[local-rl recorder] PAUSED"); }
        else { _paused = false; Emit("session_resume"); Console.WriteLine("[local-rl recorder] RECORDING"); }
        WriteStatus(_paused ? "paused" : "recording");
    }

    static bool ConsentGranted()
    {
        var p = Path.Combine(DefaultCtrl, "consent.json");
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(p));
            var r = doc.RootElement;
            if (!r.TryGetProperty("granted_at", out var g) || g.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined) return false;
            return r.GetProperty("sources").GetProperty("windows_recorder").GetBoolean();
        }
        catch { return false; }
    }

    static double Now() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;

    [DllImport("kernel32.dll")] static extern uint WTSGetActiveConsoleSessionId();
    static int? ConsoleSessionId() { try { var v = WTSGetActiveConsoleSessionId(); return v == 0xFFFFFFFF ? null : (int)v; } catch { return null; } }
}

sealed class KeyBox
{
    public double PauseSeconds = 1.5;
    string _buf = "";
    double? _start;
    double _last;
    int _redacted;

    public List<KeyItem> Key(string? chars, string keyName, string[] mods, double ts, bool secure)
    {
        var outp = new List<KeyItem>();
        if (_last > 0 && ts - _last > PauseSeconds) outp.AddRange(Flush());
        _last = ts;
        bool combo = mods.Any(m => m is "ctrl" or "alt" or "win");
        if (secure)
        {
            if (_buf.Length > 0) outp.AddRange(Flush());
            _start ??= ts; _redacted++; return outp;
        }
        if (_redacted > 0) outp.AddRange(Flush());
        if (combo) { outp.AddRange(Flush()); outp.Add(new KeyItem("shortcut", string.Join("+", mods.Concat(new[] { keyName })), ts, ts, 0, false)); }
        else if (!string.IsNullOrEmpty(chars) && !char.IsControl(chars[0])) { _start ??= ts; _buf += chars; }
        else if (keyName == "delete" && _buf.Length > 0) _buf = _buf[..^1];
        else { outp.AddRange(Flush()); outp.Add(new KeyItem("key", keyName, ts, ts, 0, false)); }
        return outp;
    }
    public List<KeyItem> FlushIfIdle(double now) => (_start != null && now - _last > PauseSeconds) ? Flush() : new();
    public List<KeyItem> Flush()
    {
        var start = _start; var n = _redacted; var buf = _buf; var last = _last;
        _buf = ""; _start = null; _redacted = 0;
        if (start is null) return new();
        if (n > 0) return new() { new KeyItem("type_text", "[REDACTED:secure]", start.Value, last, n, true) };
        if (buf.Length == 0) return new();
        return new() { new KeyItem("type_text", buf, start.Value, last, buf.Length, false) };
    }
}

readonly record struct KeyItem(string Kind, string? Text, double Ts, double EndTs, int Chars, bool Secure);
