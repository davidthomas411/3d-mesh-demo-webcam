"""FIT_SURFACE=0 leaves the surface stage out of the live depth fit (depth/tracker.py). Needs no body model and no camera."""
import importlib

import numpy as np


class RecordingBody:
    """Stands in for BodyFit: notes how fit() was called and reports that nobody is in the depth image."""
    def __init__(self):
        self.calls = []

    def fit(self, V, frame, **kw):
        self.calls.append(kw)
        return V, None, {"ok": False, "reason": "the body is not in the depth image"}


def run(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("FIT_SURFACE", raising=False)
    else:
        monkeypatch.setenv("FIT_SURFACE", value)
    import depth.tracker as tracker
    tracker = importlib.reload(tracker)
    body, state = RecordingBody(), tracker.FitState()
    model = {"owner": 1, "mesh_id": 1, "verts": np.zeros((4, 3)), "cam_t_mm": np.zeros(3)}
    assert tracker.fit_one(state, body, model, frame=None) is None
    return body.calls


def test_the_surface_stage_is_on_unless_switched_off(monkeypatch):
    calls = run(monkeypatch, None)
    assert calls and all(c["surface"] is True for c in calls)


def test_fit_surface_0_switches_the_surface_stage_off(monkeypatch):
    calls = run(monkeypatch, "0")
    assert calls and all(c["surface"] is False for c in calls)
