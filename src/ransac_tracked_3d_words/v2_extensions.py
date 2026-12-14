"""v0.2.0 Extensions: Metallic material presets and After Effects 2.5D Null track ExtendScript exporter."""

from __future__ import annotations

MATERIAL_PRESETS: dict[str, dict[str, float]] = {
    "silver": {"base": 245.0, "falloff": 70.0, "sheen": 28.0},
    "warm-gold": {"base": 238.0, "falloff": 64.0, "sheen": 34.0},
    "obsidian": {"base": 92.0, "falloff": 40.0, "sheen": 18.0},
}


def export_shifts_to_ae_jsx(shifts: list[tuple[float, float, float]], fps: float = 30.0, comp_w: int = 1080, comp_h: int = 1920) -> str:
    cx, cy = comp_w / 2.0, comp_h / 2.0
    lines = [
        "(function() {",
        "  var comp = app.project.activeItem;",
        "  if (!comp) return;",
        "  var trk = comp.layers.addNull();",
        '  trk.name = "RANSAC_Tracked_Null";',
    ]
    for frame_idx, (dx, dy, scale) in enumerate(shifts):
        t = round(frame_idx / fps, 5)
        px, py = round(cx + dx, 2), round(cy + dy, 2)
        sc = round(scale * 100.0, 2)
        lines.append(f"  trk.property('Position').setValueAtTime({t}, [{px}, {py}]);")
        lines.append(f"  trk.property('Scale').setValueAtTime({t}, [{sc}, {sc}]);")
    lines.append("})();")
    return "\n".join(lines)
