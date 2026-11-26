using System.Windows.Automation;
using System.Diagnostics;

namespace LocalRlRecorder;

/// <summary>UI Automation (IUIAutomation / System.Windows.Automation) — not MSAA alone.</summary>
static class Uia
{
    public static (string? name, string? exe, int pid) ForegroundApp()
    {
        try
        {
            var hwnd = GetForegroundWindow();
            GetWindowThreadProcessId(hwnd, out uint pid);
            using var p = Process.GetProcessById((int)pid);
            return (p.MainWindowTitle, p.MainModule?.FileName, (int)pid);
        }
        catch { return (null, null, 0); }
    }

    public static Dictionary<string, object?>? Focused(bool excluded)
    {
        try { return Describe(AutomationElement.FocusedElement, excluded); }
        catch { return null; }
    }

    public static Dictionary<string, object?>? AtPoint(int x, int y, bool excluded)
    {
        try { return Describe(AutomationElement.FromPoint(new System.Windows.Point(x, y)), excluded); }
        catch { return null; }
    }

    public static Dictionary<string, object?>? Snapshot(int maxDepth, int maxNodes, bool excluded)
    {
        try
        {
            var root = AutomationElement.FocusedElement;
            if (root == null) return null;
            try
            {
                var win = root.Current.ControlType == ControlType.Window ? root
                    : root.FindFirst(TreeScope.Ancestors, new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.Window));
                if (win != null) root = win;
            }
            catch { }
            int budget = maxNodes;
            return Walk(root, maxDepth, ref budget, excluded);
        }
        catch { return null; }
    }

    public static Dictionary<string, object?>? Describe(AutomationElement? el, bool excluded)
    {
        if (el is null) return null;
        var d = new Dictionary<string, object?>();
        try
        {
            var c = el.Current;
            d["role"] = c.ControlType.ProgrammaticName;          // e.g. ControlType.Edit
            d["title"] = excluded ? null : Redaction.Clean(c.Name);
            d["identifier"] = excluded ? null : c.AutomationId;
            d["class"] = c.ClassName;
            bool pwd = false;
            try { pwd = c.IsPassword; } catch { }
            if (pwd || excluded || (c.ControlType == ControlType.Edit && LooksLikePassword(c)))
            {
                d["secure"] = true;
                d["value"] = "[REDACTED:secure]";
            }
            else
            {
                try {
                    if (el.TryGetCurrentPattern(ValuePattern.Pattern, out var pat) && pat is ValuePattern vp)
                        d["value"] = Redaction.Clean(vp.Current.Value);
                } catch { }
            }
            var r = c.BoundingRectangle;
            d["frame"] = new[] { (int)r.X, (int)r.Y, (int)r.Width, (int)r.Height };
        }
        catch { }
        return d;
    }

    static bool LooksLikePassword(AutomationElement.AutomationElementInformation c)
        => (c.Name ?? "").Contains("password", StringComparison.OrdinalIgnoreCase)
        || (c.AutomationId ?? "").Contains("Password", StringComparison.OrdinalIgnoreCase);

    static Dictionary<string, object?> Walk(AutomationElement el, int depth, ref int budget, bool excluded)
    {
        budget--;
        var node = Describe(el, excluded) ?? new();
        if (depth <= 0 || budget <= 0) return node;
        var kids = new List<Dictionary<string, object?>>();
        try
        {
            var walker = TreeWalker.ControlViewWalker;
            var ch = walker.GetFirstChild(el);
            while (ch != null)
            {
                if (budget <= 0) { node["truncated"] = true; break; }
                kids.Add(Walk(ch, depth - 1, ref budget, excluded));
                ch = walker.GetNextSibling(ch);
            }
        }
        catch { }
        if (kids.Count > 0) node["children"] = kids;
        return node;
    }


    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
}
