import numpy as np
import pytest

from ..training.factory import MaskService, MockMaskGenerator


def test_mask_service_positive_negative_and_iterative_refinement():
    service = MaskService(generator=MockMaskGenerator(radius_ratio=0.2), max_sessions=4)
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    # 1. Positive point creates a foreground region around (50, 50)
    sid, pred1 = service.generate_mask(
        image=img,
        include_points=[(50, 50)],
        exclude_points=[],
    )
    assert pred1.mask.shape == (100, 100)
    assert pred1.mask[50, 50] is np.True_
    assert pred1.coverage_ratio > 0.0
    assert service.active_session_count() == 1

    # 2. Iterative refinement on same session with negative point carves out center
    sid2, pred2 = service.generate_mask(
        image=img,
        include_points=[],
        exclude_points=[(50, 50)],
        session_id=sid,
    )
    assert sid2 == sid
    assert pred2.mask[50, 50] is np.False_
    assert pred2.coverage_ratio < pred1.coverage_ratio

    # 3. Resetting logits ignores prior region
    _, pred3 = service.generate_mask(
        image=img,
        include_points=[(15, 15)],
        exclude_points=[],
        session_id=sid,
        reset_logits=True,
    )
    assert pred3.mask[15, 15] is np.True_
    assert pred3.mask[50, 50] is np.False_

    assert service.clear_session(sid) is True
    assert service.active_session_count() == 0


def test_mask_service_rejects_empty_points_and_clamps_bounds():
    service = MaskService(generator=MockMaskGenerator())
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        service.generate_mask(image=img, include_points=[], exclude_points=[])

    # Out-of-bounds points are clamped safely instead of crashing
    _, pred = service.generate_mask(
        image=img,
        include_points=[(-10, 999)],
        exclude_points=[],
    )
    assert pred.mask.shape == (64, 64)
    assert pred.mask[63, 0] is np.True_
