using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Styling;
using Avalonia.Threading;
using OpenUtau.Core;
using OpenUtau.Core.Ustx;

namespace Gliss.ComputePitch;

internal sealed class ConfigWindow : Window {
    // HttpClient is safe to share; the server serialises inference with a lock.
    private static readonly HttpClient Client = new() { Timeout = TimeSpan.FromMinutes(10) };

    private static readonly string[] LangLabels = { "Auto detect", "Chinese", "Japanese" };
    private static readonly string[] LangValues = { "auto", "zh", "ja" };
    private static readonly string[] PresetLabels =
        { "(default)", "balanced", "rich_ornament", "gentle_lyric", "ratio1", "ratio2", "ratio3", "ratio4", "ratio5" };
    private static readonly string[] PresetValues =
        { "", "balanced", "rich_ornament", "gentle_lyric", "ratio1", "ratio2", "ratio3", "ratio4", "ratio5" };
    private static readonly string[] ZhPresetValues = { "", "balanced", "rich_ornament", "gentle_lyric" };
    private static readonly string[] JaPresetValues = { "", "ratio1", "ratio2", "ratio3", "ratio4", "ratio5" };
    private static readonly string[] RegularizeLabels = { "Smooth (recommended)", "Raw" };
    private static readonly string[] RegularizeValues = { "10ms_clean", "none" };
    private static readonly string[] DeviceLabels = { "Auto", "CPU", "CUDA", "DirectML" };
    private static readonly string[] DeviceValues = { "auto", "cpu", "cuda", "directml" };

    private readonly UProject project;
    private readonly UVoicePart part;
    private readonly List<UNote> notes;
    private readonly DocManager docManager;
    private readonly PluginSettings settings;

    private readonly ComboBox langBox;
    private readonly ComboBox presetBox;
    private readonly ComboBox regularizeBox;
    private readonly NumericUpDown stepsNum;
    private readonly NumericUpDown seedNum;
    private readonly CheckBox tensionCheck;
    private readonly NumericUpDown tensionNum;
    private readonly CheckBox cfgCheck;
    private readonly NumericUpDown cfgNum;
    private readonly TextBox serverBox;
    private readonly ComboBox deviceBox;
    private readonly TextBlock statusText;
    private readonly Button runButton;
    private readonly Button benchmarkButton;
    private readonly Button tuneButton;
    private readonly CancellationTokenSource cts = new();
    private string[] presetValues = PresetValues;

    public ConfigWindow(UProject project, UVoicePart part, List<UNote> notes,
        DocManager docManager, PluginSettings settings) {
        this.project = project;
        this.part = part;
        this.notes = notes;
        this.docManager = docManager;
        this.settings = settings;

        Title = "Gliss: Compute Pitch";
        Width = 560;
        SizeToContent = SizeToContent.Height;
        CanResize = false;
        Styles.Add(new Style(x => x.OfType<NumericUpDown>().Template().OfType<TextBox>()) {
            Setters = {
                new Setter(TextBox.HeightProperty, 28d),
                new Setter(TextBox.MinHeightProperty, 0d),
                new Setter(TextBox.PaddingProperty, new Thickness(6, 0)),
                new Setter(TextBox.MarginProperty, new Thickness(0)),
                new Setter(TextBox.VerticalAlignmentProperty, VerticalAlignment.Center),
                new Setter(TextBox.VerticalContentAlignmentProperty, VerticalAlignment.Center),
            }
        });

        langBox = new ComboBox { ItemsSource = LangLabels, SelectedIndex = IndexOf(LangValues, settings.Lang, 0), Width = 200 };
        presetBox = new ComboBox { ItemsSource = PresetLabels, SelectedIndex = IndexOf(PresetValues, settings.Preset, 0), Width = 200 };
        regularizeBox = new ComboBox {
            ItemsSource = RegularizeLabels, SelectedIndex = IndexOf(RegularizeValues, settings.Regularize, 0), Width = 200
        };
        stepsNum = new NumericUpDown {
            Minimum = 4, Maximum = 128, Increment = 1, Value = settings.Steps,
            Text = settings.Steps.ToString(CultureInfo.InvariantCulture), Width = 200, Height = 28
        };
        seedNum = new NumericUpDown {
            Minimum = -2147483648m, Maximum = 2147483647m, Increment = 1, Value = settings.Seed,
            Text = settings.Seed.ToString(CultureInfo.InvariantCulture), Width = 200, Height = 28
        };
        tensionCheck = new CheckBox { IsChecked = settings.Tension.HasValue, VerticalAlignment = VerticalAlignment.Center };
        decimal tension = (decimal?)settings.Tension ?? 1.0m;
        tensionNum = new NumericUpDown {
            Minimum = 0.4m, Maximum = 1.8m, Increment = 0.05m,
            Value = tension, Text = tension.ToString(CultureInfo.InvariantCulture),
            IsEnabled = settings.Tension.HasValue, Width = 200, Height = 28
        };
        cfgCheck = new CheckBox { IsChecked = settings.Cfg.HasValue, VerticalAlignment = VerticalAlignment.Center };
        decimal cfg = (decimal?)settings.Cfg ?? 1.55m;
        cfgNum = new NumericUpDown {
            Minimum = 0.5m, Maximum = 4.0m, Increment = 0.05m,
            Value = cfg, Text = cfg.ToString(CultureInfo.InvariantCulture),
            IsEnabled = settings.Cfg.HasValue, Width = 200, Height = 28
        };
        serverBox = new TextBox { Text = settings.ServerUrl, Width = 440, PlaceholderText = "http://127.0.0.1:8765" };
        deviceBox = new ComboBox { ItemsSource = DeviceLabels, SelectedIndex = IndexOf(DeviceValues, settings.Device, 0), Width = 120 };
        statusText = new TextBlock { Text = "", TextWrapping = TextWrapping.Wrap, Foreground = Brushes.OrangeRed };
        runButton = new Button { Content = "Run", Width = 100, HorizontalAlignment = HorizontalAlignment.Right };
        benchmarkButton = new Button { Content = "Benchmark", Width = 100, HorizontalAlignment = HorizontalAlignment.Right };
        tuneButton = new Button { Content = "Tune Workers", Width = 110, HorizontalAlignment = HorizontalAlignment.Right };
        var cancelButton = new Button { Content = "Cancel", Width = 100, HorizontalAlignment = HorizontalAlignment.Right };

        tensionCheck.IsCheckedChanged += (_, _) => tensionNum.IsEnabled = tensionCheck.IsChecked == true;
        cfgCheck.IsCheckedChanged += (_, _) => cfgNum.IsEnabled = cfgCheck.IsChecked == true;
        langBox.SelectionChanged += (_, _) => UpdatePresetOptions();
        UpdatePresetOptions();
        runButton.Click += OnRun;
        benchmarkButton.Click += OnBenchmark;
        tuneButton.Click += OnTuneWorkers;
        cancelButton.Click += OnCancel;

        var panel = new StackPanel { Margin = new Thickness(16), Spacing = 8 };
        panel.Children.Add(Heading("Gliss will compute pitch for the selected notes."));
        panel.Children.Add(Row("Language", langBox));
        panel.Children.Add(Row("Style preset", presetBox));
        panel.Children.Add(Row("Refinement steps (more = slower, finer)", stepsNum));
        panel.Children.Add(Row("Random seed", seedNum));
        panel.Children.Add(Row("Smoothing", regularizeBox));
        panel.Children.Add(Row(tensionCheck, "Override tension", tensionNum));
        panel.Children.Add(Row(cfgCheck, "Override guidance (CFG)", cfgNum));
        panel.Children.Add(Row(deviceBox, "Device", new TextBlock {
            Text = "auto/cpu/cuda/directml", Width = 120, VerticalAlignment = VerticalAlignment.Center,
            Foreground = Brushes.Gray
        }));
        panel.Children.Add(Heading("Server"));
        panel.Children.Add(serverBox);
        panel.Children.Add(new TextBlock {
            Text = "Start it with: python server/gliss_server.py --ckpt <checkpoint> --device cpu",
            FontSize = 11, Foreground = Brushes.Gray, TextWrapping = TextWrapping.Wrap
        });
        panel.Children.Add(statusText);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8,
            HorizontalAlignment = HorizontalAlignment.Right };
        buttons.Children.Add(cancelButton);
        buttons.Children.Add(benchmarkButton);
        buttons.Children.Add(tuneButton);
        buttons.Children.Add(runButton);
        panel.Children.Add(buttons);
        Content = panel;

        // First-run tuning: if settings.json doesn't exist yet, prompt the user
        // to benchmark and tune concurrent workers before opening the main window.
        var settingsPath = Path.Combine(PathManager.Inst.PluginsPath, "Gliss.ComputePitch", "settings.json");
        if (!File.Exists(settingsPath)) {
            _ = Task.Run(async () => {
                await TuneWorkersFlow();
                // After tuning, open the main config window (this window is already shown).
                Dispatcher.UIThread.Post(() => {
                    statusText.Text = "Tuning complete. Adjust settings above, then hit Run.";
                });
            });
        }
    }

    private static TextBlock Heading(string text) => new() {
        Text = text, FontWeight = FontWeight.Bold, TextWrapping = TextWrapping.Wrap
    };

    private static StackPanel Row(string label, Control control) {
        var row = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        row.Children.Add(new TextBlock { Text = label, Width = 260, VerticalAlignment = VerticalAlignment.Center,
            TextWrapping = TextWrapping.Wrap });
        row.Children.Add(control);
        return row;
    }

    private static StackPanel Row(Control control1, string label, Control control2) {
        var row = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        row.Children.Add(control1);
        row.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center });
        row.Children.Add(control2);
        return row;
    }

    private static int IndexOf(string[] values, string selected, int fallback) {
        int index = Array.IndexOf(values, selected ?? "");
        return index >= 0 ? index : fallback;
    }

    private void UpdatePresetOptions() {
        string current = presetBox.SelectedIndex >= 0 && presetBox.SelectedIndex < presetValues.Length
            ? presetValues[presetBox.SelectedIndex]
            : "";
        string lang = LangValues[langBox.SelectedIndex];
        string[] allowed = lang == "zh" ? ZhPresetValues : lang == "ja" ? JaPresetValues : PresetValues;
        var labels = new string[allowed.Length];
        for (int i = 0; i < allowed.Length; i++) {
            labels[i] = PresetLabels[Array.IndexOf(PresetValues, allowed[i])];
        }
        presetBox.ItemsSource = labels;
        presetValues = allowed;
        int index = Array.IndexOf(allowed, current);
        presetBox.SelectedIndex = index >= 0 ? index : 0;
    }

    private string SelectedPreset =>
        presetBox.SelectedIndex >= 0 && presetBox.SelectedIndex < presetValues.Length
            ? presetValues[presetBox.SelectedIndex]
            : "";

    private void OnCancel(object? sender, RoutedEventArgs e) {
        statusText.Text = "Cancelled.";
        cts.Cancel();
        Close();
    }

    protected override void OnClosed(EventArgs e) {
        cts.Cancel();
        cts.Dispose();
        base.OnClosed(e);
    }

    private async void OnRun(object? sender, RoutedEventArgs e) {
        statusText.Text = "";
        string url = serverBox.Text?.Trim() ?? "";
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps)) {
            statusText.Text = "Enter a valid server URL, e.g. http://127.0.0.1:8765";
            return;
        }

        settings.Lang = LangValues[langBox.SelectedIndex];
        settings.Preset = SelectedPreset;
        settings.Regularize = RegularizeValues[regularizeBox.SelectedIndex];
        settings.Steps = (int)(stepsNum.Value ?? 16);
        settings.Seed = (int)(seedNum.Value ?? 42);
        settings.Tension = tensionCheck.IsChecked == true ? (double?)(tensionNum.Value ?? 1.0m) : null;
        settings.Cfg = cfgCheck.IsChecked == true ? (double?)(cfgNum.Value ?? 1.55m) : null;
        settings.ServerUrl = url;
        settings.Device = DeviceValues[deviceBox.SelectedIndex];

        runButton.IsEnabled = false;
        try {
            var runs = ComputePitchEdit.SplitRuns(notes);
            var responses = new List<InferResponse>(runs.Count);
            for (int i = 0; i < runs.Count; i++) {
                if (cts.IsCancellationRequested) {
                    statusText.Text = "Cancelled.";
                    return;
                }
                statusText.Text = $"Computing phrase {i + 1}/{runs.Count}…";
                string ust = ComputePitchEdit.BuildUst(project, part, runs[i]);
                var request = ComputePitchEdit.BuildRequest(settings, ust);
                responses.Add(await PostAsync(new Uri(uri, "/infer"), request, cts.Token));
            }
            if (cts.IsCancellationRequested) {
                statusText.Text = "Cancelled.";
                return;
            }
            for (int i = 0; i < runs.Count; i++) {
                ComputePitchEdit.ValidateResponse(runs[i], responses[i]);
            }
            docManager.StartUndoGroup("gliss.compute_pitch");
            try {
                for (int i = 0; i < runs.Count; i++) {
                    ComputePitchEdit.ApplyContours(project, part, runs[i], responses[i], docManager);
                }
            } catch {
                docManager.RollBackUndoGroup();
                throw;
            } finally {
                docManager.EndUndoGroup();
            }
            settings.Save();
            Close();
        } catch (HttpRequestException) {
            statusText.Text = $"Cannot reach Gliss server at {url}. " +
                              "Start: python server/gliss_server.py --ckpt <path> --device cpu";
        } catch (OperationCanceledException) {
            statusText.Text = cts.IsCancellationRequested ? "Cancelled." : "Server timed out.";
        } catch (InferHttpException ex) {
            if (ex.Code == "server_busy") {
                statusText.Text = "Server busy, try again.";
            } else if ((int)ex.Status >= 500) {
                statusText.Text = $"Server error: {ex.Message} (see server console)";
            } else {
                statusText.Text = $"Server error: {ex.Message}";
            }
        } catch (JsonException) {
            statusText.Text = "Unexpected server response.";
        } catch (Exception ex) {
            statusText.Text = $"Unexpected server response: {ex.Message}";
        } finally {
            runButton.IsEnabled = true;
            benchmarkButton.IsEnabled = true;
        }
    }

    private async void OnBenchmark(object? sender, RoutedEventArgs e) {
        runButton.IsEnabled = false;
        benchmarkButton.IsEnabled = false;
        statusText.Text = "Benchmarking server…";
        try {
            string url = serverBox.Text?.Trim() ?? "";
            if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) ||
                (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps)) {
                statusText.Text = "Enter a valid server URL, e.g. http://127.0.0.1:8765";
                return;
            }
            settings.Lang = LangValues[langBox.SelectedIndex];
            settings.Device = DeviceValues[deviceBox.SelectedIndex];

            // Ask the server how many concurrent workers it has.
            int? workers = await FetchWorkerCount(new Uri(uri, "/health"));
            int concurrent = workers ?? 1;

            // Benchmark with the user's actual selected notes (capped for speed).
            var benchNotes = notes;
            var benchNoteCount = benchNotes.Count;
            if (benchNoteCount > 16) {
                benchNotes = benchNotes.Take(16).ToList();
                benchNoteCount = 16;
            }

            string ust = ComputePitchEdit.BuildUst(project, part, benchNotes);
            var request = ComputePitchEdit.BuildRequest(settings, ust);
            var sw = Stopwatch.StartNew();
            await PostAsync(new Uri(uri, "/infer"), request, cts.Token);
            sw.Stop();

            string concurrencyHint = concurrent <= 1
                ? "Server handles one request at a time. Maximum concurrent = 1."
                : $"Server accepts {concurrent} concurrent inference requests. Maximum concurrent = {concurrent}.";
            string perfHint = concurrent <= 1
                ? " For faster rendering, select more notes together or restart the server with --workers N."
                : " Increase --workers for more parallel batches (each worker costs ~1 checkpoint of RAM/VRAM).";

            string benchSuffix = totalNoteCountHint(benchNoteCount, notes.Count);
            statusText.Text = $"Latency: {sw.ElapsedMilliseconds}ms ({benchSuffix}). {concurrencyHint}{perfHint}";
        } catch (HttpRequestException) {
            statusText.Text = "Cannot reach Gliss server. Start: python server/gliss_server.py --ckpt <path> --device cpu";
        } catch (OperationCanceledException) {
            statusText.Text = cts.IsCancellationRequested ? "Cancelled." : "Server timed out.";
        } catch (InferHttpException ex) {
            if (ex.Code == "server_busy") {
                statusText.Text = "Server busy, try again.";
            } else if ((int)ex.Status >= 500) {
                statusText.Text = $"Server error: {ex.Message} (see server console)";
            } else {
                statusText.Text = $"Server error: {ex.Message}";
            }
        } catch (Exception ex) {
            statusText.Text = $"Benchmark failed: {ex.Message}";
        } finally {
            runButton.IsEnabled = true;
            benchmarkButton.IsEnabled = true;
            tuneButton.IsEnabled = true;
        }
    }

    private async void OnTuneWorkers(object? sender, RoutedEventArgs e) {
        await TuneWorkersFlow();
    }

    /// <summary>First-run / on-demand tuning flow: benchmark, then let the user pick worker count.</summary>
    private async Task TuneWorkersFlow() {
        runButton.IsEnabled = false;
        benchmarkButton.IsEnabled = false;
        tuneButton.IsEnabled = false;
        try {
            string url = serverBox.Text?.Trim() ?? "";
            if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) ||
                (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps)) {
                statusText.Text = "Enter a valid server URL before tuning.";
                return;
            }

            // Step 1: read current worker count.
            int? currentWorkers = await FetchWorkerCount(new Uri(uri, "/workers"));
            if (currentWorkers == null) {
                statusText.Text = "Could not read worker count from server.";
                return;
            }

            // Step 2: benchmark with the user's actual selected notes (capped for speed).
            settings.Lang = LangValues[langBox.SelectedIndex];
            settings.Preset = SelectedPreset;

            var benchNotes = notes;
            var benchNoteCount = benchNotes.Count;
            if (benchNoteCount > 16) {
                benchNotes = benchNotes.Take(16).ToList();
                benchNoteCount = 16;
            }

            string ust = ComputePitchEdit.BuildUst(project, part, benchNotes);
            var request = ComputePitchEdit.BuildRequest(settings, ust);
            var sw = Stopwatch.StartNew();
            await PostAsync(new Uri(uri, "/infer"), request, cts.Token);
            sw.Stop();

            // Step 3: show tuning dialog.
            await ShowTuningDialog(currentWorkers.Value, sw.ElapsedMilliseconds, uri, benchNoteCount, notes.Count);
        } catch (HttpRequestException) {
            statusText.Text = "Cannot reach Gliss server for tuning.";
        } catch (OperationCanceledException) {
            statusText.Text = "Tuning cancelled.";
        } catch (Exception ex) {
            statusText.Text = $"Tuning failed: {ex.Message}";
        } finally {
            runButton.IsEnabled = true;
            benchmarkButton.IsEnabled = true;
            tuneButton.IsEnabled = true;
        }
    }

    /// <summary>Modal dialog: show benchmark result and let user pick target worker count.</summary>
    private async Task ShowTuningDialog(int currentWorkers, long latencyMs, Uri serverUri, int benchNoteCount, int totalNoteCount) {
        var dialog = new Window {
            Title = "Tune Concurrent Workers",
            Width = 460,
            SizeToContent = SizeToContent.Height,
            CanResize = false,
        };
        var panel = new StackPanel { Margin = new Thickness(20), Spacing = 12 };
        panel.Children.Add(new TextBlock {
            Text = "Gliss Concurrent Worker Tuning",
            FontWeight = FontWeight.Bold,
            FontSize = 16,
        });
        panel.Children.Add(new TextBlock {
            Text = benchNoteCount < totalNoteCount
                ? $"Benchmark ({benchNoteCount} of {totalNoteCount} selected notes): {latencyMs}ms\n" +
                  $"Current server workers: {currentWorkers}\n" +
                  $"Each worker loads one full checkpoint (~124 MB RAM/VRAM)."
                : $"Benchmark ({totalNoteCount} selected notes): {latencyMs}ms\n" +
                  $"Current server workers: {currentWorkers}\n" +
                  $"Each worker loads one full checkpoint (~124 MB RAM/VRAM).",
            TextWrapping = TextWrapping.Wrap,
        });
        var workersBox = new TextBox { Text = currentWorkers.ToString(), Width = 120 };
        panel.Children.Add(new StackPanel {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            Children = {
                new TextBlock { Text = "Target concurrent workers:", VerticalAlignment = VerticalAlignment.Center },
                workersBox,
            },
        });
        var hint = new TextBlock {
            Text = "Start with 1. Increase if your GPU/CPU has headroom; each worker costs ~1 checkpoint of memory.",
            FontSize = 11,
            Foreground = Brushes.Gray,
            TextWrapping = TextWrapping.Wrap,
        };
        panel.Children.Add(hint);
        var status = new TextBlock { Text = "", Foreground = Brushes.OrangeRed, TextWrapping = TextWrapping.Wrap };
        panel.Children.Add(status);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8, HorizontalAlignment = HorizontalAlignment.Right };
        var cancelBtn = new Button { Content = "Cancel", Width = 80 };
        var applyBtn = new Button { Content = "Apply", Width = 80 };
        buttons.Children.Add(cancelBtn);
        buttons.Children.Add(applyBtn);
        panel.Children.Add(buttons);
        dialog.Content = panel;

        cancelBtn.Click += (_, _) => dialog.Close();
        applyBtn.Click += async (_, _) => {
            if (!int.TryParse(workersBox.Text, out var target) || target < 1) {
                status.Text = "Enter a valid integer >= 1.";
                return;
            }
            try {
                using var content = new StringContent(
                    $"{{\"workers\":{target}}}", Encoding.UTF8, "application/json");
                using var resp = await Client.PostAsync(new Uri(serverUri, "/workers"), content, cts.Token);
                if (!resp.IsSuccessStatusCode) {
                    status.Text = $"Server rejected tuning: HTTP {(int)resp.StatusCode}.";
                    return;
                }
                settings.Workers = target;
                settings.Save();
                status.Foreground = Brushes.Green;
                status.Text = $"Worker pool set to {target}. Close this window and hit Run.";
                // Auto-close after a moment
                _ = Task.Delay(1500).ContinueWith(_ => {
                    Avalonia.Threading.Dispatcher.UIThread.Post(() => dialog.Close());
                });
            } catch (Exception ex) {
                status.Text = $"Tuning failed: {ex.Message}";
            }
        };
        await dialog.ShowDialog(this);
    }

    /// <summary>Human-readable benchmark note count suffix.</summary>
    private static string totalNoteCountHint(int benchNoteCount, int totalNoteCount) {
        return benchNoteCount < totalNoteCount
            ? $"{benchNoteCount} of {totalNoteCount} notes (capped for speed)"
            : $"{totalNoteCount} notes";
    }

    /// <summary>Queries GET /health and returns the server's worker count, or null on failure.</summary>
    private static async Task<int?> FetchWorkerCount(Uri healthUrl) {
        try {
            using var resp = await Client.GetAsync(healthUrl);
            if (!resp.IsSuccessStatusCode) return null;
            using var doc = await JsonDocument.ParseAsync(await resp.Content.ReadAsStreamAsync());
            if (doc.RootElement.TryGetProperty("workers", out var w)) {
                return w.GetInt32();
            }
        } catch {
            // Ignore; benchmark still runs without knowing worker count.
        }
        return null;
    }

    private static async Task<InferResponse> PostAsync(Uri url, InferRequest request, CancellationToken token) {
        string json = JsonSerializer.Serialize(request, ComputePitchEdit.JsonOptions);
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        using var response = await Client.PostAsync(url, content, token);
        string body = await response.Content.ReadAsStringAsync(token);
        if (!response.IsSuccessStatusCode) {
            string code = "";
            string message = "";
            try {
                var error = JsonSerializer.Deserialize<ErrorEnvelope>(body, ComputePitchEdit.JsonOptions);
                code = error?.Error?.Code ?? "";
                message = error?.Error?.Message ?? "";
            } catch (JsonException) {
                // A non-JSON error body still gets a useful status message.
            }
            throw new InferHttpException(response.StatusCode, code,
                string.IsNullOrEmpty(message) ? $"Server returned HTTP {(int)response.StatusCode}." : message);
        }
        return JsonSerializer.Deserialize<InferResponse>(body, ComputePitchEdit.JsonOptions)
               ?? throw new JsonException("Empty server response.");
    }
}