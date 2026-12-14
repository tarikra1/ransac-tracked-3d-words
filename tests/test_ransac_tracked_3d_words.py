import json
from ransac_tracked_3d_words import __version__
from ransac_tracked_3d_words.cli import main as cli_main


def test_cli_info_json(capsys):
    rc = cli_main(["--info-json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "ransac-tracked-3d-words"
    assert payload["version"] == __version__

from ransac_tracked_3d_words.compositor import render_brushed_silver_word


def test_render_brushed_silver_3d_word():
    bgra, shadow = render_brushed_silver_word("STUDIO", canvas_w=480, canvas_h=220, depth_px=10)
    assert bgra.shape == (220, 480, 4)
    assert shadow.shape == (220, 480)
    assert int(bgra[..., 3].max()) == 255
