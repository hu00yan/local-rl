using System.Diagnostics;
using System.Runtime.InteropServices;

namespace LocalRlRecorder;

/// <summary>WH_KEYBOARD_LL / WH_MOUSE_LL, listen-only: always calls CallNextHookEx, never swallows input.</summary>
sealed class Hooks : IDisposable
{
    const int WH_KEYBOARD_LL = 13, WH_MOUSE_LL = 14;
    const int WM_KEYDOWN = 0x0100, WM_SYSKEYDOWN = 0x0104;
    const int WM_LBUTTONDOWN = 0x0201, WM_RBUTTONDOWN = 0x0204, WM_MBUTTONDOWN = 0x0207, WM_MOUSEWHEEL = 0x020A, WM_MOUSEHWHEEL = 0x020E;

    public Action<RawKey>? OnKey;
    public Action<RawClick>? OnClick;
    public Action<RawScroll>? OnScroll;

    LowLevelProc? _kbProc, _msProc; // keep alive
    IntPtr _kb = IntPtr.Zero, _ms = IntPtr.Zero;

    public void Start()
    {
        _kbProc = Keyboard;
        _msProc = Mouse;
        using var self = Process.GetCurrentProcess();
        var h = GetModuleHandle(self.MainModule!.ModuleName);
        _kb = SetWindowsHookEx(WH_KEYBOARD_LL, _kbProc, h, 0);
        _ms = SetWindowsHookEx(WH_MOUSE_LL, _msProc, h, 0);
        if (_kb == IntPtr.Zero || _ms == IntPtr.Zero)
            throw new InvalidOperationException("SetWindowsHookEx failed. The process needs to run in an interactive desktop session.");
    }

    public void Dispose()
    {
        if (_kb != IntPtr.Zero) UnhookWindowsHookEx(_kb);
        if (_ms != IntPtr.Zero) UnhookWindowsHookEx(_ms);
        _kb = _ms = IntPtr.Zero;
    }

    IntPtr Keyboard(int nCode, IntPtr wParam, IntPtr lParam)
    {
        if (nCode >= 0 && (wParam == (IntPtr)WM_KEYDOWN || wParam == (IntPtr)WM_SYSKEYDOWN))
        {
            var data = Marshal.PtrToStructure<KBDLLHOOKSTRUCT>(lParam);
            OnKey?.Invoke(RawKey.FromVk(data.vkCode));
        }
        return CallNextHookEx(IntPtr.Zero, nCode, wParam, lParam);
    }

    IntPtr Mouse(int nCode, IntPtr wParam, IntPtr lParam)
    {
        if (nCode >= 0)
        {
            var data = Marshal.PtrToStructure<MSLLHOOKSTRUCT>(lParam);
            int msg = wParam.ToInt32();
            if (msg is WM_LBUTTONDOWN or WM_RBUTTONDOWN or WM_MBUTTONDOWN)
            {
                string button = msg == WM_LBUTTONDOWN ? "left" : msg == WM_RBUTTONDOWN ? "right" : "middle";
                OnClick?.Invoke(new RawClick(data.pt.x, data.pt.y, button, 1));
            }
            else if (msg is WM_MOUSEWHEEL or WM_MOUSEHWHEEL)
            {
                int delta = (short)((data.mouseData >> 16) & 0xffff);
                int ticks = delta / 120;
                if (msg == WM_MOUSEWHEEL) OnScroll?.Invoke(new RawScroll(data.pt.x, data.pt.y, 0, ticks));
                else OnScroll?.Invoke(new RawScroll(data.pt.x, data.pt.y, ticks, 0));
            }
        }
        return CallNextHookEx(IntPtr.Zero, nCode, wParam, lParam);
    }

    delegate IntPtr LowLevelProc(int nCode, IntPtr wParam, IntPtr lParam);

    [StructLayout(LayoutKind.Sequential)] struct POINT { public int x, y; }
    [StructLayout(LayoutKind.Sequential)] struct KBDLLHOOKSTRUCT { public uint vkCode, scanCode, flags, time; public UIntPtr dwExtraInfo; }
    [StructLayout(LayoutKind.Sequential)] struct MSLLHOOKSTRUCT { public POINT pt; public uint mouseData, flags, time; public UIntPtr dwExtraInfo; }

    [DllImport("user32.dll", SetLastError = true)] static extern IntPtr SetWindowsHookEx(int idHook, LowLevelProc lpfn, IntPtr hMod, uint dwThreadId);
    [DllImport("user32.dll")] static extern bool UnhookWindowsHookEx(IntPtr hhk);
    [DllImport("user32.dll")] static extern IntPtr CallNextHookEx(IntPtr hhk, int nCode, IntPtr wParam, IntPtr lParam);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr GetModuleHandle(string lpModuleName);
}

readonly record struct RawClick(int X, int Y, string Button, int Clicks);
readonly record struct RawScroll(int X, int Y, int Dx, int Dy);

readonly record struct RawKey(string? Chars, string KeyName, string[] Modifiers)
{
    public static RawKey FromVk(uint vk)
    {
        bool shift = (GetKeyState(0x10) & 0x8000) != 0;
        bool ctrl  = (GetKeyState(0x11) & 0x8000) != 0;
        bool alt   = (GetKeyState(0x12) & 0x8000) != 0;
        bool win   = (GetKeyState(0x5B) & 0x8000) != 0 || (GetKeyState(0x5C) & 0x8000) != 0;
        var mods = new List<string>();
        if (ctrl) mods.Add("ctrl"); if (alt) mods.Add("alt"); if (shift) mods.Add("shift"); if (win) mods.Add("win");
        string name = KeyNameFromVk(vk);
        string? chars = null;
        if (name is "shift" or "ctrl" or "alt" or "win") return new RawKey(null, name, mods.ToArray());
        if (name.Length == 1) chars = shift ? name.ToUpperInvariant() : name;
        if (name == "space") chars = " ";
        return new RawKey(chars, name, mods.ToArray());
    }

    static string KeyNameFromVk(uint vk) => vk switch
    {
        0x08 => "delete", 0x09 => "tab", 0x0D => "return", 0x1B => "escape",
        0x20 => "space", 0x21 => "page_up", 0x22 => "page_down", 0x23 => "end", 0x24 => "home",
        0x25 => "left", 0x26 => "up", 0x27 => "right", 0x28 => "down", 0x2E => "forward_delete",
        0x10 or 0xA0 or 0xA1 => "shift", 0x11 or 0xA2 or 0xA3 => "ctrl",
        0x12 or 0xA4 or 0xA5 => "alt", 0x5B or 0x5C => "win",
        >= 0x30 and <= 0x39 => ((char)vk).ToString(),
        >= 0x41 and <= 0x5A => ((char)('a' + (vk - 0x41))).ToString(),
        >= 0x70 and <= 0x7B => "f" + (vk - 0x6F),
        _ => "key" + vk,
    };

    [DllImport("user32.dll")] static extern short GetKeyState(int nVirtKey);
}
