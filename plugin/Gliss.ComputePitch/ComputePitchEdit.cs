using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Layout;
using Avalonia.Media;
using OpenUtau.Core;
using OpenUtau.Core.Editing;
using OpenUtau.Core.Format;
using OpenUtau.Core.Ustx;

namespace Gliss.ComputePitch;

public sealed class ComputePitchEdit : BatchEdit {
    public string Name => "Gliss: Compute Pitch";
    public bool IsAsync => false;

    internal static readonly JsonSerializerOptions JsonOptions = new() { PropertyNameCaseInsensitive = true };

    public void Run(UProject project, UVoicePart part, List<UNote> selectedNotes, DocManager docManager) {
        if (selectedNotes == null || selectedNotes.Count == 0) {
            ShowError("Select notes in the piano roll first, then choose Gliss: Compute Pitch.");
            return;
        }
        var notes = selectedNotes.OrderBy(n => n.position).ToList();
        var settings = PluginSettings.Load();
        var window = new ConfigWindow(project, part, notes, docManager, settings);
        var owner = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.MainWindow;
        if (owner != null) {
            window.ShowDialog(owner);
        } else {
            window.Show();
        }
    }

    private static void ShowError(string message) {
        var window = new Window { Title = "Gliss: Compute Pitch", Width = 380, SizeToContent = SizeToContent.Height };
        var panel = new StackPanel { Margin = new Thickness(16), Spacing = 12 };
        panel.Children.Add(new TextBlock { Text = message, TextWrapping = TextWrapping.Wrap });
        var ok = new Button { Content = "OK", Width = 80, HorizontalAlignment = HorizontalAlignment.Right };
        ok.Click += (_, _) => window.Close();
        panel.Children.Add(ok);
        window.Content = panel;
        var owner = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.MainWindow;
        if (owner != null) {
            window.ShowDialog(owner);
        } else {
            window.Show();
        }
    }

    /// <summary>Splits a position-sorted selection into runs whose adjacent notes touch.</summary>
    internal static List<List<UNote>> SplitRuns(List<UNote> notes) {
        var runs = new List<List<UNote>>();
        for (int i = 0; i < notes.Count; i++) {
            if (i == 0 || notes[i - 1].End != notes[i].position) {
                runs.Add(new List<UNote>());
            }
            runs[^1].Add(notes[i]);
        }
        return runs;
    }

    /// <summary>True when adjacent sorted notes touch (no unselected note between them).</summary>
    internal static bool IsContiguous(List<UNote> notes) {
        for (int i = 0; i + 1 < notes.Count; i++) {
            if (notes[i].End != notes[i + 1].position) {
                return false;
            }
        }
        return true;
    }

    /// <summary>Serialises selected notes (already sorted) as one Mode2 UST block each.</summary>
    internal static string BuildUst(UProject project, UVoicePart part, List<UNote> notes) {
        double bpm = project.timeAxis.GetBpmAtTick(part.position + notes[0].position);
        var text = new StringBuilder();
        text.Append("[#SETTING]\nTempo=").Append(bpm.ToString("0.####", CultureInfo.InvariantCulture)).Append("\n\n");
        for (int i = 0; i < notes.Count; i++) {
            var note = notes[i];
            bool isRest = string.IsNullOrWhiteSpace(note.lyric) || note.lyric.Trim().Equals("R", StringComparison.OrdinalIgnoreCase);
            text.Append("[#").Append(i).Append("]\n");
            text.Append("Lyric=").Append(isRest ? "R" : Escape(note.lyric)).Append('\n');
            text.Append("NoteNum=").Append(isRest ? 0 : note.tone).Append('\n');
            text.Append("Length=").Append(note.duration).Append("\n\n");
        }
        text.Append("[#TRACKEND]\n");
        return text.ToString();
    }

    private static string Escape(string value) =>
        value.Replace("\r", "").Replace("\n", "\\n").Replace("=", "\\=");

    internal static InferRequest BuildRequest(PluginSettings settings, string ust) =>
        new(1, settings.Lang, settings.Preset, settings.Steps, settings.Seed,
            settings.Tension, settings.Cfg, settings.Regularize, ust);

    internal static void ValidateResponse(List<UNote> notes, InferResponse response) {
        if (response.Notes == null || response.Notes.Count != notes.Count) {
            throw new InvalidDataException("Server returned a different number of notes than were sent.");
        }
        for (int i = 0; i < notes.Count; i++) {
            var returned = response.Notes[i];
            if (returned.Index != i) {
                throw new InvalidDataException("Server note indices do not match the sent notes.");
            }
            var contour = returned.PitchContour64;
            var grid = returned.GridTauMs;
            if ((contour == null) != (grid == null) ||
                (contour != null && (contour.Length != 64 || grid!.Length != 64))) {
                throw new InvalidDataException("Server returned a contour of unexpected length.");
            }
        }
    }

    /// <summary>Maps one note's contour to clamped 5-tick cells without modifying the project.</summary>
    internal static List<(int X, int Y)> MapNotePoints(
        UNote note, int durMs, double[]? contour, double[]? gridTauMs) {
        var points = new List<(int X, int Y)>();
        if (note.duration < 20 || contour == null || gridTauMs == null) {
            return points; // rest / breath or too short to be worth a curve
        }
        int minX = (int)Math.Ceiling(note.position / 5.0) * 5;
        int maxX = (int)Math.Floor(note.End / 5.0) * 5;
        if (minX > maxX) {
            return points;
        }
        for (int j = 0; j < 64; j++) {
            double tau = gridTauMs[j];
            if (tau < 0 || tau > durMs) {
                continue; // skip the -45ms scoop so it cannot overwrite a previous note
            }
            double local = Math.Round(tau * note.duration / durMs);
            int x = (int)Math.Round((note.position + Math.Clamp(local, 0, note.duration)) / 5.0) * 5;
            // Own-cell clamping prevents boundary-tick collisions between adjacent runs.
            x = Math.Clamp(x, minX, maxX);
            int y = (int)Math.Clamp(Math.Round(contour[j] * 10.0), -1200, 1200);
            points.Add((x, y));
        }
        return points;
    }

    /// <summary>
    /// Writes returned 0.1-semitone contours into the part-relative PITD curve (cents, 5-tick grid).
    /// Throws when the response does not map 1:1 to the sent notes, so nothing is written then.
    /// </summary>
    internal static void ApplyContours(UProject project, UVoicePart part, List<UNote> notes,
        InferResponse response, DocManager docManager) {
        if (!IsContiguous(notes)) {
            throw new InvalidDataException(
                "Select a contiguous phrase: unselected notes between selected notes would lose their pitch curve.");
        }
        ValidateResponse(notes, response);
        var points = new SortedDictionary<int, int>();
        int minX = int.MaxValue;
        int maxX = int.MinValue;
        for (int i = 0; i < notes.Count; i++) {
            var returned = response.Notes[i];
            foreach (var (x, y) in MapNotePoints(
                notes[i], returned.DurMs, returned.PitchContour64, returned.GridTauMs)) {
                points[x] = y; // later grid points win on a duplicate tick
                minX = Math.Min(minX, x);
                maxX = Math.Max(maxX, x);
            }
        }
        if (points.Count == 0) {
            return;
        }
        if (!project.expressions.TryGetValue(Ustx.PITD, out var descriptor)) {
            throw new InvalidDataException("Project has no PITD expression descriptor.");
        }
        var curve = part.curves.FirstOrDefault(c => c.abbr == Ustx.PITD);
        var oldXs = curve?.xs.ToArray() ?? Array.Empty<int>();
        var oldYs = curve?.ys.ToArray() ?? Array.Empty<int>();
        var oldBreaks = curve?.breaks?.ToArray() ?? Array.Empty<int>();
        var (newXs, newYs) = UCurve.ReplaceRange(
            oldXs, oldYs, minX, maxX,
            points.Select(pair => (pair.Key, pair.Value)), descriptor);
        var newBreaks = oldBreaks.Where(b => b < minX || b > maxX).ToArray();

        docManager.ExecuteCmd(new MergedSetCurveCommand(
            project, part, Ustx.PITD, oldXs, oldYs, oldBreaks, newXs, newYs, newBreaks));
    }
}

internal sealed record InferRequest(
    [property: JsonPropertyName("version")] int Version,
    [property: JsonPropertyName("lang")] string Lang,
    [property: JsonPropertyName("preset")] string Preset,
    [property: JsonPropertyName("steps")] int Steps,
    [property: JsonPropertyName("seed")] int Seed,
    [property: JsonPropertyName("tension")] double? Tension,
    [property: JsonPropertyName("cfg")] double? Cfg,
    [property: JsonPropertyName("regularize")] string Regularize,
    [property: JsonPropertyName("ust")] string Ust);

internal sealed record InferResponse(
    [property: JsonPropertyName("version")] int Version,
    [property: JsonPropertyName("lang")] string Lang,
    [property: JsonPropertyName("preset")] string Preset,
    [property: JsonPropertyName("notes")] List<InferNote> Notes);

internal sealed record InferNote(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("dur_ms")] int DurMs,
    [property: JsonPropertyName("length_ticks")] int LengthTicks,
    [property: JsonPropertyName("pitch_contour_64")] double[]? PitchContour64,
    [property: JsonPropertyName("grid_tau_ms")] double[]? GridTauMs);

internal sealed record ErrorEnvelope(
    [property: JsonPropertyName("error")] ErrorBody? Error);

internal sealed record ErrorBody(
    [property: JsonPropertyName("code")] string? Code,
    [property: JsonPropertyName("message")] string? Message);

internal sealed class InferHttpException : Exception {
    public HttpStatusCode Status { get; }
    public string Code { get; }

    public InferHttpException(HttpStatusCode status, string code, string message) : base(message) {
        Status = status;
        Code = code;
    }
}
