from ransac_tracked_3d_words.v2_extensions import MATERIAL_PRESETS, export_shifts_to_ae_jsx


def test_ae_jsx_track_exporter():
    jsx = export_shifts_to_ae_jsx([(0.0, 0.0, 1.0), (12.5, -4.0, 1.02)], fps=30.0)
    assert "RANSAC_Tracked_Null" in jsx
    assert "[552.5, 956.0]" in jsx
    assert "warm-gold" in MATERIAL_PRESETS
