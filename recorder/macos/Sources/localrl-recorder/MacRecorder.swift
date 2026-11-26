#if os(macOS)
import AppKit
import ApplicationServices
import SystemConfiguration
import CoreGraphics
import Foundation
import Darwin
import RecorderCore

// MARK: - AX helpers

private func axAttr(_ el: AXUIElement, _ name: String) -> CFTypeRef? {
    var v: CFTypeRef?
    return AXUIElementCopyAttributeValue(el, name as CFString, &v) == .success ? v : nil
}

private func axString(_ el: AXUIElement, _ name: String) -> String? {
    guard let v = axAttr(el, name) else { return nil }
    if let s = v as? String { return s }
    if let n = v as? NSNumber { return n.stringValue }
    return nil
}

private func axFrame(_ el: AXUIElement) -> [JSONValue]? {
    guard let p = axAttr(el, kAXPositionAttribute), let s = axAttr(el, kAXSizeAttribute),
          CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else { return nil }
    var pt = CGPoint.zero, sz = CGSize.zero
    AXValueGetValue(p as! AXValue, .cgPoint, &pt)
    AXValueGetValue(s as! AXValue, .cgSize, &sz)
    return [.int(Int(pt.x)), .int(Int(pt.y)), .int(Int(sz.width)), .int(Int(sz.height))]
}

// MARK: - Recorder

final class MacRecorder {
    let opts: Options
    let writer: JSONLWriter
    let session = "rec-" + ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
    let policy: RedactionPolicy
    let keys = KeyCoalescer()
    let systemWide = AXUIElementCreateSystemWide()

    var frontPID: pid_t = 0
    var frontBundle: String?
    var frontName: String?
    var focusedSecure = false
    var axObserver: AXObserver?
    var tap: CFMachPort?
    var shotTimer: Timer?
    var flushTimer: Timer?
    var statusTimer: Timer?
    var paused = false
    var eventCount = 0

    init(opts: Options) throws {
        self.opts = opts
        var p = RedactionPolicy()
        p.recordKeystrokeText = opts.recordText
        policy = p
        writer = try JSONLWriter(path: (opts.out as NSString).appendingPathComponent("\(session).jsonl"))
    }

    var appExcluded: Bool { policy.isExcludedApp(bundleID: frontBundle, name: frontName) }

    func emit(_ type: String, text: String? = nil, ts: Double = Date().timeIntervalSince1970, _ extra: [String: JSONValue] = [:]) {
        var e = extra
        if let b = frontBundle { e["bundle_id"] = .string(b) }
        if let n = frontName { e["app"] = .string(n) }
        e["os"] = .string("macos")
        if paused && type != "session_pause" && type != "session_end" && type != "session_resume" { return }
        writer.write(RecorderEvent(type: type, ts: ts, session: session, text: text, extra: e))
        eventCount += 1
    }

    // MARK: element description (redacted)
    func describe(_ el: AXUIElement) -> [String: JSONValue] {
        let role = axString(el, kAXRoleAttribute)
        let subrole = axString(el, kAXSubroleAttribute)
        let secure = policy.isSecure(role: role, subrole: subrole) || appExcluded
        var d: [String: JSONValue] = [:]
        if let r = role { d["role"] = .string(r) }
        if let s = subrole { d["subrole"] = .string(s) }
        if !appExcluded {
            if let t = policy.clean(axString(el, kAXTitleAttribute)) { d["title"] = .string(t) }
            if let t = policy.clean(axString(el, kAXDescriptionAttribute)) { d["desc"] = .string(t) }
            if let t = policy.clean(axString(el, kAXIdentifierAttribute)) { d["identifier"] = .string(t) }
        }
        if secure { d["value"] = .string("[REDACTED:secure]"); d["secure"] = .bool(true) }
        else if let v = policy.clean(axString(el, kAXValueAttribute)) { d["value"] = .string(v) }
        if let f = axFrame(el) { d["frame"] = .array(f) }
        return d
    }

    func snapshot(_ el: AXUIElement, depth: Int, budget: inout Int) -> JSONValue {
        budget -= 1
        var node = describe(el)
        if depth > 0, budget > 0, let kids = axAttr(el, kAXChildrenAttribute) as? [AXUIElement], !kids.isEmpty {
            var arr: [JSONValue] = []
            for k in kids {
                if budget <= 0 { node["truncated"] = .bool(true); break }
                arr.append(snapshot(k, depth: depth - 1, budget: &budget))
            }
            node["children"] = .array(arr)
        }
        return .object(node)
    }

    // MARK: focus / window
    func focusChanged() {
        flushKeys()
        guard let f = axAttr(systemWide, kAXFocusedUIElementAttribute), CFGetTypeID(f) == AXUIElementGetTypeID() else { return }
        let el = f as! AXUIElement
        let d = describe(el)
        focusedSecure = (d["secure"] == .bool(true))
        emit("focus", d)
    }

    func windowChanged(_ appEl: AXUIElement) {
        flushKeys()
        if appExcluded { emit("ui_snapshot", ["redacted": .bool(true)]); return }
        guard let w = axAttr(appEl, kAXFocusedWindowAttribute), CFGetTypeID(w) == AXUIElementGetTypeID() else { return }
        var budget = opts.axMaxNodes
        let tree = snapshot(w as! AXUIElement, depth: opts.axDepth, budget: &budget)
        emit("ui_snapshot", text: policy.clean(axString(w as! AXUIElement, kAXTitleAttribute)),
             ["tree": tree, "nodes": .int(opts.axMaxNodes - budget)])
    }

    func observe(app: NSRunningApplication) {
        if let o = axObserver {
            CFRunLoopRemoveSource(CFRunLoopGetCurrent(), AXObserverGetRunLoopSource(o), .defaultMode)
            axObserver = nil
        }
        frontPID = app.processIdentifier
        frontBundle = app.bundleIdentifier
        frontName = app.localizedName
        emit("app_activated", text: appExcluded ? nil : app.localizedName, ["excluded": .bool(appExcluded)])
        let appEl = AXUIElementCreateApplication(frontPID)
        var obs: AXObserver?
        let cb: AXObserverCallback = { _, element, notification, refcon in
            guard let refcon else { return }
            let me = Unmanaged<MacRecorder>.fromOpaque(refcon).takeUnretainedValue()
            let n = notification as String
            if n == kAXFocusedUIElementChangedNotification { me.focusChanged() }
            else if n == kAXFocusedWindowChangedNotification || n == kAXMainWindowChangedNotification {
                me.windowChanged(AXUIElementCreateApplication(me.frontPID))
            } else if n == kAXTitleChangedNotification {
                me.emit("title_changed", text: me.appExcluded ? nil : me.policy.clean(axString(element, kAXTitleAttribute)))
            }
        }
        guard AXObserverCreate(frontPID, cb, &obs) == .success, let o = obs else { return }
        let ref = Unmanaged.passUnretained(self).toOpaque()
        for n in [kAXFocusedUIElementChangedNotification, kAXFocusedWindowChangedNotification,
                  kAXMainWindowChangedNotification, kAXTitleChangedNotification] {
            AXObserverAddNotification(o, appEl, n as CFString, ref)
        }
        CFRunLoopAddSource(CFRunLoopGetCurrent(), AXObserverGetRunLoopSource(o), .defaultMode)
        axObserver = o
        windowChanged(appEl)
        focusChanged()
    }

    // MARK: keyboard / mouse
    func flushKeys() { for o in keys.flush() { emitKey(o) } }

    func emitKey(_ o: KeyCoalescer.Output) {
        switch o {
        case .typed(let text, let s, let e):
            emit("type_text", text: policy.recordKeystrokeText ? policy.clean(text) : nil, ts: s,
                 ["end_ts": .double(e), "chars": .int(text.count)])
        case .redacted(let n, let s, let e):
            emit("type_text", text: "[REDACTED:secure]", ts: s, ["end_ts": .double(e), "chars": .int(n), "secure": .bool(true)])
        case .shortcut(let k, let ts): emit("shortcut", text: appExcluded ? nil : k, ts: ts)
        case .special(let k, let ts): emit("key", text: k, ts: ts)
        }
    }

    static func keyName(_ code: Int64) -> String {
        switch code {
        case 36: return "return"; case 48: return "tab"; case 49: return "space"; case 51: return "delete"
        case 53: return "escape"; case 117: return "forward_delete"; case 123: return "left"; case 124: return "right"
        case 125: return "down"; case 126: return "up"; case 115: return "home"; case 119: return "end"
        case 116: return "page_up"; case 121: return "page_down"
        default: return "key\(code)"
        }
    }

    func handle(type: CGEventType, event: CGEvent) {
        if paused { return }
        let ts = Date().timeIntervalSince1970
        switch type {
        case .keyDown:
            var len = 0
            var buf = [UniChar](repeating: 0, count: 8)
            event.keyboardGetUnicodeString(maxStringLength: 8, actualStringLength: &len, unicodeString: &buf)
            let chars = len > 0 ? String(utf16CodeUnits: buf, count: len) : nil
            let code = event.getIntegerValueField(.keyboardEventKeycode)
            var mods: [String] = []
            let f = event.flags
            if f.contains(.maskCommand) { mods.append("cmd") }
            if f.contains(.maskControl) { mods.append("ctrl") }
            if f.contains(.maskAlternate) { mods.append("opt") }
            if f.contains(.maskShift) { mods.append("shift") }
            let named = MacRecorder.keyName(code)
            let keyName = named.hasPrefix("key") ? (chars?.lowercased() ?? named) : named
            let secure = focusedSecure || appExcluded
            for o in keys.key(chars: named.hasPrefix("key") || named == "space" ? chars : nil, keyName: keyName,
                              modifiers: mods, ts: ts, secure: secure) { emitKey(o) }
        case .leftMouseDown, .rightMouseDown, .otherMouseDown:
            flushKeys()
            let loc = event.location
            let button = type == .leftMouseDown ? "left" : (type == .rightMouseDown ? "right" : "other")
            let clicks = event.getIntegerValueField(.mouseEventClickState)
            DispatchQueue.main.async { [self] in
                var el: AXUIElement?
                var extra: [String: JSONValue] = ["x": .int(Int(loc.x)), "y": .int(Int(loc.y)),
                                                  "button": .string(button), "clicks": .int(Int(clicks))]
                if AXUIElementCopyElementAtPosition(systemWide, Float(loc.x), Float(loc.y), &el) == .success, let el {
                    extra["target"] = .object(describe(el))
                }
                emit("click", ts: ts, extra)
            }
        case .scrollWheel:
            let dy = event.getIntegerValueField(.scrollWheelEventDeltaAxis1)
            let dx = event.getIntegerValueField(.scrollWheelEventDeltaAxis2)
            emit("scroll", ts: ts, ["dx": .int(Int(dx)), "dy": .int(Int(dy)),
                                     "x": .int(Int(event.location.x)), "y": .int(Int(event.location.y))])
        default: break
        }
    }

    func startTap() -> Bool {
        let types: [CGEventType] = [.keyDown, .leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]
        let mask = types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << CGEventMask($1.rawValue)) }
        let cb: CGEventTapCallBack = { _, type, event, refcon in
            if let refcon {
                let me = Unmanaged<MacRecorder>.fromOpaque(refcon).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    if let t = me.tap { CGEvent.tapEnable(tap: t, enable: true) }
                } else {
                    me.handle(type: type, event: event)
                }
            }
            return Unmanaged.passUnretained(event)  // listen-only: never modify or swallow input
        }
        guard let t = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
                                        eventsOfInterest: mask, callback: cb,
                                        userInfo: Unmanaged.passUnretained(self).toOpaque()) else { return false }
        tap = t
        let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, t, 0)
        CFRunLoopAddSource(CFRunLoopGetCurrent(), src, .commonModes)
        CGEvent.tapEnable(tap: t, enable: true)
        return true
    }

    // MARK: optional screenshots (opt-in, low rate). Skipped for excluded apps / secure focus.
    func startScreenshots(every sec: Double) {
        let dir = (opts.out as NSString).appendingPathComponent("\(session)-shots")
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        shotTimer = Timer.scheduledTimer(withTimeInterval: max(sec, 1.0), repeats: true) { [weak self] _ in
            guard let self, !self.appExcluded, !self.focusedSecure else { return }
            let path = (dir as NSString).appendingPathComponent("\(Int(Date().timeIntervalSince1970 * 1000)).jpg")
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
            p.arguments = ["-x", "-t", "jpg", path]   // -x: no sound. Needs Screen Recording permission.
            try? p.run()
            p.waitUntilExit()
            if p.terminationStatus == 0 { self.emit("screenshot", ["path": .string(path)]) }
        }
    }

    func start() -> Bool {
        emit("session_start", ["schema_version": .string(schemaVersion), "screenshots": .bool(opts.screenshotsEvery != nil)])
        guard startTap() else { return false }
        NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didActivateApplicationNotification,
                                                          object: nil, queue: .main) { [weak self] note in
            if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication {
                self?.observe(app: app)
            }
        }
        if let app = NSWorkspace.shared.frontmostApplication { observe(app: app) }
        if let s = opts.screenshotsEvery { startScreenshots(every: s) }
        writeStatus()
        flushTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            if !self.paused {
                for o in self.keys.flushIfIdle(now: Date().timeIntervalSince1970) { self.emitKey(o) }
            }
        }
        statusTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            let st = self.paused ? "PAUSED" : "RECORDING"
            print("[local-rl recorder] \(st)  session=\(self.session)  events=\(self.eventCount)  file=\(self.writer.path)")
            self.writeStatus()
        }
        return true
    }

    func setPaused(_ p: Bool) {
        if p == paused { return }
        if p {
            flushKeys()
            paused = true
            emit("session_pause")
            print("[local-rl recorder] PAUSED  events=\(eventCount)  file=\(writer.path)  (kill -USR1 \(getpid()) to resume)")
        } else {
            paused = false
            emit("session_resume")
            print("[local-rl recorder] RECORDING  events=\(eventCount)  file=\(writer.path)")
        }
        writeStatus()
    }

    func writeStatus() {
        let dir = opts.controlDir
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        let state = paused ? "paused" : "recording"
        let obj: [String: Any] = [
            "state": state, "pid": getpid(), "session_id": session, "path": writer.path,
            "events": eventCount, "os": "macos", "started_at": session,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted]) {
            let url = URL(fileURLWithPath: dir).appendingPathComponent("recorder.status.json")
            try? data.write(to: url, options: .atomic)
        }
        try? "\(getpid())".write(toFile: (dir as NSString).appendingPathComponent("recorder.pid"),
                                  atomically: true, encoding: .utf8)
    }

    func stop() {
        flushKeys()
        emit("session_end")
        writer.close()
        // mark stopped
        let dir = opts.controlDir
        let obj: [String: Any] = ["state": "stopped", "pid": getpid(), "session_id": session,
                                  "path": writer.path, "events": eventCount, "os": "macos"]
        if let data = try? JSONSerialization.data(withJSONObject: obj) {
            try? data.write(to: URL(fileURLWithPath: dir).appendingPathComponent("recorder.status.json"))
        }
    }
}

// MARK: - permissions + entry point

func checkPermissions(prompt: Bool) -> (ax: Bool, input: Bool) {
    let axOpts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: prompt] as CFDictionary
    let ax = AXIsProcessTrustedWithOptions(axOpts)
    var input = CGPreflightListenEventAccess()
    if !input && prompt { input = CGRequestListenEventAccess() }
    return (ax, input)
}

func consoleUserMatches() -> Bool {
    let current = NSUserName()
    // Fast-user-switch: do not record another person's console session.
    let console = (SCDynamicStoreCopyConsoleUser(nil, nil, nil) as String?) ?? current
    return console == current
}

func runRecorder(_ opts: Options) {
    let perms = checkPermissions(prompt: true)
    print("Accessibility: \(perms.ax ? "granted" : "MISSING")")
    print("Input Monitoring: \(perms.input ? "granted" : "MISSING")")
    if !perms.ax || !perms.input {
        print("""
        First-run on a Mac (do this once):
          1. System Settings → Privacy & Security → Accessibility
             Click +, add THIS binary (recorder/macos/.build/release/localrl-recorder)
             and the Terminal (or iTerm / VS Code) you launched it from. Toggle them on.
          2. System Settings → Privacy & Security → Input Monitoring
             Add the same binary (and Terminal). Toggle on.
          3. Fully quit the terminal (Cmd-Q) and open it again, then re-run.
             Input Monitoring is only applied to new processes.
          If the binary is not in the list: click + and browse to
            <repo>/recorder/macos/.build/release/localrl-recorder
        """)
    }
    if opts.checkOnly { exit(perms.ax && perms.input ? 0 : 1) }
    guard opts.iConsent || Consent.granted() else {
        print("No consent. Run `python -m local_rl consent init --grant macos_recorder` or pass --i-consent.")
        exit(3)
    }
    guard perms.ax, perms.input else {
        print("Grant the missing permissions, Cmd-Q the terminal, and re-run.")
        exit(4)
    }
    if !consoleUserMatches() {
        print("This is not the console user's session; refusing to record another user.")
        exit(7)
    }
    let pidPath = (opts.controlDir as NSString).appendingPathComponent("recorder.pid")
    if let s = try? String(contentsOfFile: pidPath, encoding: .utf8), let old = Int32(s.trimmingCharacters(in: .whitespacesAndNewlines)) {
        if kill(old, 0) == 0 {
            print("Already running as pid \(old). python -m local_rl record status / stop")
            exit(9)
        }
    }
    let rec: MacRecorder
    do { rec = try MacRecorder(opts: opts) } catch { print("cannot open output: \(error)"); exit(5) }
    guard rec.start() else {
        print("CGEventTap creation failed. Input Monitoring often takes effect only after Cmd-Q and reopening the terminal.")
        exit(6)
    }
    print("Recording this user's session only. Output: \(rec.writer.path)")
    print("Ctrl-C to stop. Pause: kill -USR1 \(getpid()). Or: python -m local_rl record pause|stop")
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    signal(SIGUSR1, SIG_IGN)
    signal(SIGUSR2, SIG_IGN)
    let onStop = { rec.stop(); print("\nsaved \(rec.writer.path)  events=\(rec.eventCount)"); exit(0) }
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    sigInt.setEventHandler(handler: onStop); sigInt.resume()
    let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigTerm.setEventHandler(handler: onStop); sigTerm.resume()
    let sigUsr1 = DispatchSource.makeSignalSource(signal: SIGUSR1, queue: .main)
    sigUsr1.setEventHandler { rec.setPaused(!rec.paused) }; sigUsr1.resume()
    let sigUsr2 = DispatchSource.makeSignalSource(signal: SIGUSR2, queue: .main)
    sigUsr2.setEventHandler { rec.setPaused(false) }; sigUsr2.resume()
    withExtendedLifetime((rec, sigInt, sigTerm, sigUsr1, sigUsr2)) { RunLoop.main.run() }
}
#endif
