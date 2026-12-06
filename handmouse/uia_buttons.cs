using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Automation;

// This helper never invokes controls or sends native mouse input.
internal static class UiaButtons
{
    [DllImport("user32.dll")]
    private static extern bool SetProcessDpiAwarenessContext(IntPtr context);

    private static readonly Condition Button = new PropertyCondition(
        AutomationElement.ControlTypeProperty, ControlType.Button);

    [MTAThread]
    public static void Main(string[] args)
    {
        if (!SetProcessDpiAwarenessContext(new IntPtr(-4)))
            return;

        Console.OutputEncoding = new UTF8Encoding(false);
        var json = new JavaScriptSerializer();
        TextWriter trace = Array.IndexOf(args, "--diagnostics") >= 0 ? Console.Error : null;
        Console.WriteLine("ready");
        string line;
        while ((line = Console.ReadLine()) != null)
        {
            try
            {
                var observed = trace == null ? null : new List<object>();
                var items = FindButtons(line, trace, observed);
                Console.WriteLine(json.Serialize(new {items = items, observed = observed}));
            }
            catch (Exception error)
            {
                Console.WriteLine(json.Serialize(new {error = error.GetType().Name}));
            }
        }
    }

    private static List<object> FindButtons(string line, TextWriter trace, List<object> observed)
    {
        var args = line.Split(' ');
        var hwnd = new IntPtr(long.Parse(args[0]));
        Rect? scope = null, keep = null;
        if (args.Length >= 4)
        {
            var x = int.Parse(args[1]);
            var y = int.Parse(args[2]);
            var radius = int.Parse(args[3]);
            scope = new Rect(x - radius, y - radius, 2 * radius, 2 * radius);
            if (args.Length == 8)
                keep = new Rect(new Point(int.Parse(args[4]), int.Parse(args[5])),
                                new Point(int.Parse(args[6]), int.Parse(args[7])));
        }
        var clock = Stopwatch.StartNew();
        Mark(trace, "root", clock, 0);
        var root = AutomationElement.FromHandle(hwnd);
        var request = new CacheRequest();
        request.Add(AutomationElement.IsEnabledProperty);
        request.Add(AutomationElement.IsOffscreenProperty);
        request.Add(AutomationElement.BoundingRectangleProperty);
        request.Add(AutomationElement.NativeWindowHandleProperty);
        request.Add(AutomationElement.RuntimeIdProperty);
        if (trace != null)
            request.Add(AutomationElement.NameProperty);
        AutomationElementCollection buttons;
        Mark(trace, "enumeration", clock, 0);
        using (request.Activate())
            buttons = root.FindAll(TreeScope.Descendants, Button);

        Mark(trace, "verification", clock, buttons.Count);
        if (buttons.Count > 128)
            throw new InvalidOperationException("Too many buttons to verify within the query budget.");

        var items = new List<object>();
        int eligible = 0, checkedCount = 0, clickable = 0;
        foreach (AutomationElement item in buttons)
        {
            try
            {
                var cached = item.Cached;
                var box = cached.BoundingRectangle;
                if (!cached.IsEnabled || cached.IsOffscreen || box.IsEmpty)
                    continue;
                eligible++;
                var rounded = new Rect(new Point(Math.Ceiling(box.Left), Math.Ceiling(box.Top)),
                                       new Point(Math.Ceiling(box.Right), Math.Ceiling(box.Bottom)));
                var bounds = new[] {rounded.Left, rounded.Top, rounded.Right, rounded.Bottom};
                var name = trace == null ? null : cached.Name;
                if (scope.HasValue && !scope.Value.IntersectsWith(rounded) && keep != rounded)
                {
                    Observe(observed, name, bounds, null, "outside_scope");
                    continue;
                }
                checkedCount++;
                Point point;
                if (!item.TryGetClickablePoint(out point))
                {
                    Observe(observed, name, bounds, null, "no_clickable_point");
                    continue;
                }
                clickable++;
                point = new Point(Math.Round(point.X), Math.Round(point.Y));
                var coordinates = new[] {point.X, point.Y};
                if (!box.Contains(point))
                {
                    Observe(observed, name, bounds, coordinates, "outside_bounds");
                    continue;
                }
                if (!item.Equals(AutomationElement.FromPoint(point)))
                {
                    Observe(observed, name, bounds, coordinates, "different_element");
                    continue;
                }
                Observe(observed, name, bounds, coordinates, "exact");
                items.Add(new {
                    key = (int[])item.GetCachedPropertyValue(AutomationElement.RuntimeIdProperty),
                    bounds = bounds,
                    point = coordinates,
                    hwnd = (uint)cached.NativeWindowHandle,
                    name = name
                });
            }
            catch (ElementNotAvailableException)
            {
                // The provider removed the element between search and hit-test.
            }
        }
        Mark(trace, "reply", clock, items.Count, eligible, clickable, checkedCount);
        return items;
    }

    private static void Observe(List<object> observed, string name, double[] bounds, double[] point, string result)
    {
        if (observed != null)
            observed.Add(new {name = (name ?? "").Substring(0, Math.Min((name ?? "").Length, 128)),
                              bounds = bounds, point = point, result = result});
    }

    private static void Mark(TextWriter trace, string phase, Stopwatch clock, int count,
                             int eligible = 0, int clickable = 0, int checkedCount = 0)
    {
        if (trace == null)
            return;
        trace.WriteLine("{0} {1} {2} {3} {4} {5}", phase,
            (long)(clock.Elapsed.TotalMilliseconds * 1000), count, eligible, clickable, checkedCount);
        trace.Flush();
    }
}
