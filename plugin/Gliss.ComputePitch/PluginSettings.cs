using System;
using System.IO;
using System.Text.Json;
using OpenUtau.Core;

namespace Gliss.ComputePitch;

internal sealed class PluginSettings {
    public string Lang { get; set; } = "auto";
    public string Preset { get; set; } = "";
    public int Steps { get; set; } = 16;
    public string Device { get; set; } = "auto";
    public int Workers { get; set; } = 1;
    public int Seed { get; set; } = 42;
    public double? Tension { get; set; }
    public double? Cfg { get; set; }
    public string Regularize { get; set; } = "10ms_clean";
    public string ServerUrl { get; set; } = "http://127.0.0.1:8765";

    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    private static string SettingsPath =>
        Path.Combine(PathManager.Inst.PluginsPath, "Gliss.ComputePitch", "settings.json");

    public static PluginSettings Load() {
        try {
            if (File.Exists(SettingsPath)) {
                return JsonSerializer.Deserialize<PluginSettings>(File.ReadAllText(SettingsPath), JsonOptions)
                       ?? new PluginSettings();
            }
        } catch (Exception) {
            // Corrupt or unreadable settings fall back to defaults.
        }
        return new PluginSettings();
    }

    public void Save() {
        try {
            var directory = Path.GetDirectoryName(SettingsPath);
            if (directory != null) {
                Directory.CreateDirectory(directory);
            }
            File.WriteAllText(SettingsPath, JsonSerializer.Serialize(this, JsonOptions));
        } catch (Exception) {
            // Never block a successful inference just because settings cannot be saved.
        }
    }
}
