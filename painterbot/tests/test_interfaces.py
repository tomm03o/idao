import json

import numpy as np
import pytest

from painterbot.calibration import calibration_program, homography
from painterbot.config import SimConfig
from painterbot.hardware import checksum, expand_program
from painterbot.strokes import Reload, Stroke, StrokeCompiler
from painterbot.targets import fast_config
from painterbot.vlm.format import parse_completion, stroke_to_vlm, strokes_to_completion, vlm_to_stroke


def test_marlin_checksum_known_value():
    # reference value from the RepRap wiki example "N3 T0"
    assert checksum("N3 T0") == 57


def test_expand_program_rejects_unmodelled_and_expands_tool_change():
    cfg = SimConfig()
    with pytest.raises(ValueError):
        expand_program("M104 S200\n", cfg)
    lines = expand_program("M6 T1\nG1 X10 Y10 F3000\n", cfg)
    assert any(l.startswith("M0 ") for l in lines)
    assert not any(l.startswith("M6") for l in lines)


def test_calibration_program_is_valid_gcode():
    cfg = SimConfig()
    g, regions = calibration_program(cfg)
    expand_program(g, cfg)  # raises if the interpreter rejects anything
    assert sum(r.kind == "fiducial" for r in regions) == 4


def test_homography_recovers_projective_map():
    src = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], float)
    H = np.array([[2.0, 0.1, 30], [0.05, 1.8, 40], [1e-4, 2e-4, 1.0]])
    p = np.c_[src, np.ones(4)] @ H.T
    dst = p[:, :2] / p[:, 2:]
    Hf = homography(src, dst)
    assert np.allclose(Hf, H / H[2, 2], atol=1e-6)


def test_vlm_language_roundtrip():
    cfg = fast_config()
    s = Stroke(0, [(10.0, 20.0), (40.0, 60.0)], [0.2, 0.9], 33.0, Reload(True, [(3, 1.5)], 0.5))
    d = stroke_to_vlm(s, cfg)
    assert d["tool"] == "round_6" and d["load"]["pans"][0][0] == "french_ultramarine"
    back = vlm_to_stroke(d, cfg)
    assert np.allclose(back.path, s.path, atol=0.1)
    txt = "<think>plan</think>\n```json\n" + strokes_to_completion([s, s], cfg) + "\n```"
    assert len(parse_completion(txt, cfg)) == 2


@pytest.mark.parametrize("bad", [
    '[{"tool":"airbrush","path":[[1,2],[3,4]]}]',
    '[{"tool":"round_6","path":[[1,2]]}]',
    '[{"tool":"pencil_HB","path":[[1,2],[3,4]],"load":{"pans":[["cadmium_red",1]]}}]',
    '[{"tool":"round_6","path":[[1,2],[3,4]],"load":{"pans":[["pink",1]]}}]',
    'no json here',
])
def test_vlm_language_rejects_invalid(bad):
    with pytest.raises((ValueError, KeyError, TypeError, IndexError)):
        parse_completion(bad, fast_config())
