import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.active_liveness_service import ActiveLivenessService  # noqa: E402


def test_analyze_no_frames():
    svc = ActiveLivenessService()
    result = svc.analyze([])
    assert result["status"] == "FAIL"
    assert result["frames"] == 0


def test_is_frozen_true_for_identical_frames():
    frame = np.full((32, 32, 3), 100, dtype=np.uint8)
    assert ActiveLivenessService._is_frozen([frame, frame.copy(), frame.copy()], 1.5) is True


def test_is_frozen_false_for_changing_frames():
    a = np.zeros((32, 32, 3), dtype=np.uint8)
    b = np.full((32, 32, 3), 255, dtype=np.uint8)
    assert ActiveLivenessService._is_frozen([a, b], 1.5) is False


def test_is_frozen_false_for_single_frame():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    assert ActiveLivenessService._is_frozen([frame], 1.5) is False


def test_skin_mask_rejects_common_mask_colors_and_accepts_skin():
    s = ActiveLivenessService._skin_mask
    for color in ([240, 240, 240], [150, 150, 150], [55, 55, 55], [120, 175, 220], [230, 224, 215]):
        patch = np.full((32, 32, 3), color, dtype=np.uint8)
        assert float(np.mean(s(patch))) == 0.0, f"Expected 0 skin ratio for mask color {color}"
    for skin in ([215, 190, 175], [190, 150, 125], [145, 105, 82]):
        patch = np.full((32, 32, 3), skin, dtype=np.uint8)
        assert float(np.mean(s(patch))) == 1.0, f"Expected 1.0 skin ratio for skin color {skin}"
