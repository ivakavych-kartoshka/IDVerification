import numpy as np

from app.services.face_service import FaceService


def test_liveness_consistency_detects_face_swap(monkeypatch):
    svc = FaceService()
    person_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    person_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    embs = [person_a, person_a, person_b, person_a]
    idx = {"i": 0}

    monkeypatch.setattr(svc, "load_image", lambda b: np.zeros((10, 10, 3), dtype=np.uint8))

    def fake_embed(_img):
        val = embs[idx["i"]]
        idx["i"] += 1
        return val

    monkeypatch.setattr(svc, "_aligned_embedding", fake_embed)

    res = svc.check_liveness_consistency(b"selfie", [b"f1", b"f2", b"f3"])
    assert res["checked"] is True
    assert res["consistent"] is False
    assert res["min_score"] == 0.0
    assert res["scores"] == [1.0, 0.0, 1.0]


def test_liveness_consistency_passes_same_person(monkeypatch):
    svc = FaceService()
    person_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    turned_a = np.array([0.85, 0.52, 0.0], dtype=np.float32)

    embs = [person_a, person_a, turned_a, turned_a]
    idx = {"i": 0}

    monkeypatch.setattr(svc, "load_image", lambda b: np.zeros((10, 10, 3), dtype=np.uint8))

    def fake_embed(_img):
        val = embs[idx["i"]]
        idx["i"] += 1
        return val

    monkeypatch.setattr(svc, "_aligned_embedding", fake_embed)

    res = svc.check_liveness_consistency(b"selfie", [b"f1", b"f2", b"f3"])
    assert res["checked"] is True
    assert res["consistent"] is True
    assert res["min_score"] > 0.8
