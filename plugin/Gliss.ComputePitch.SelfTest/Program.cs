using System;
using System.Linq;
using System.Runtime.CompilerServices;
using Gliss.ComputePitch;
using OpenUtau.Core.Ustx;

var first = Note(0, 98);
var second = Note(100, 100);
var contour = new double[64];
var firstGrid = new double[64];
var secondGrid = new double[64];
firstGrid[^1] = 1000;
secondGrid[^1] = 1000;

var firstPoints = ComputePitchEdit.MapNotePoints(first, 1000, contour, firstGrid);
var secondPoints = ComputePitchEdit.MapNotePoints(second, 1000, contour, secondGrid);
var firstTicks = firstPoints.Select(point => point.X).ToHashSet();
var secondTicks = secondPoints.Select(point => point.X).ToHashSet();
Check(firstTicks.Count > 0 && secondTicks.Count > 0, "Boundary fixture emitted no points.");
Check(!firstTicks.Overlaps(secondTicks), "Adjacent runs share a rounded boundary tick.");

foreach (var (note, points) in new[] { (first, firstPoints), (second, secondPoints) }) {
    foreach (var point in points) {
        Check(point.X >= note.position && point.X <= note.End,
            $"Tick {point.X} is outside note span [{note.position}, {note.End}].");
    }
}

var rest = Note(200, 100);
rest.lyric = "R";
Check(ComputePitchEdit.MapNotePoints(rest, 1000, null, null).Count == 0,
    "A rest with a null contour emitted points.");

Console.WriteLine($"PASS: disjoint ticks; all points in range; null/rest contour empty ({firstTicks.Count + secondTicks.Count} ticks checked).");

static UNote Note(int position, int duration) {
    // The mapper needs only these fields; avoid UNote's settings-loading constructor.
    var note = (UNote)RuntimeHelpers.GetUninitializedObject(typeof(UNote));
    note.position = position;
    note.duration = duration;
    return note;
}

static void Check(bool condition, string message) {
    if (!condition) {
        throw new Exception(message);
    }
}
