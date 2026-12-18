"""TMDSequence wiring for TextureFriction-style SIFT alignment (OpenCV)."""

from __future__ import annotations

import numpy as np
import pytest

from tmd.core.sequence import TMDSequence
from tmd.sequence.alignment import NormalMapSequenceAlignmentConfig, _has_cv2


@pytest.mark.skipif(not _has_cv2, reason="OpenCV not available")
def test_align_height_maps_sift_identity_stack() -> None:
    rng = np.random.default_rng(42)
    h, w = 48, 56
    z = rng.standard_normal((h, w)).astype(np.float32) * 0.01
    seq = TMDSequence("t")
    seq.add_frame(z.copy(), "a", {})
    seq.add_frame(z.copy(), "b", {})
    cfg = NormalMapSequenceAlignmentConfig(sift_features=300)
    info = seq.align_height_maps_sift(reference_index=0, two_pass=False, crop=False, config=cfg)
    assert info.get("method", "").startswith("opencv_sift_height")
    assert len(seq.frames) == 2
    np.testing.assert_allclose(seq.frames[0], z, rtol=0, atol=1e-5)
    np.testing.assert_allclose(seq.frames[1], z, rtol=0, atol=1e-5)


@pytest.mark.skipif(not _has_cv2, reason="OpenCV not available")
def test_align_height_maps_from_normals_identity_stack() -> None:
    rng = np.random.default_rng(7)
    h, w = 48, 56
    z = rng.standard_normal((h, w)).astype(np.float32) * 0.01
    seq = TMDSequence("t")
    seq.add_frame(z.copy(), "a", {})
    seq.add_frame(z.copy(), "b", {})
    cfg = NormalMapSequenceAlignmentConfig(sift_features=300)
    info = seq.align_height_maps_from_normals(
        reference_index=0, two_pass=False, crop=False, config=cfg
    )
    assert info.get("registration_source") == "normals"
    assert len(seq.frames) == 2
    np.testing.assert_allclose(seq.frames[0], z, rtol=0, atol=2e-4)
    np.testing.assert_allclose(seq.frames[1], z, rtol=0, atol=2e-4)


@pytest.mark.skipif(not _has_cv2, reason="OpenCV not available")
def test_align_height_maps_sift_restores_order_with_reference_index() -> None:
    """reference_index=1 should treat frame 1 as SIFT anchor (algorithm frame 0) then unpermute."""
    h, w = 32, 40
    z0 = np.zeros((h, w), dtype=np.float32)
    z1 = np.ones((h, w), dtype=np.float32) * 0.5
    seq = TMDSequence("t")
    seq.add_frame(z0.copy(), "0", {})
    seq.add_frame(z1.copy(), "1", {})
    cfg = NormalMapSequenceAlignmentConfig(sift_features=200)
    info = seq.align_height_maps_sift(reference_index=1, two_pass=False, crop=False, config=cfg)
    assert info["reference_index"] == 1
    assert seq.frames[0].shape == (h, w)
    assert seq.frames[1].shape == (h, w)
    np.testing.assert_array_equal(seq.frames[0], z0)
    np.testing.assert_array_equal(seq.frames[1], z1)


@pytest.mark.skipif(not _has_cv2, reason="OpenCV not available")
def test_sequential_wear_metrics_align_before_sift() -> None:
    rng = np.random.default_rng(1)
    h, w = 40, 44
    z = rng.standard_normal((h, w)).astype(np.float32) * 0.02
    seq = TMDSequence("w")
    seq.add_frame(z.copy(), "a", {})
    seq.add_frame(z.copy(), "b", {})
    cfg = NormalMapSequenceAlignmentConfig(sift_features=250)
    out = seq.sequential_wear_metrics(
        dx_mm=0.01,
        dy_mm=0.01,
        reference_index=0,
        align_before="sift",
        align_sift_kwargs={"two_pass": False, "crop": False, "config": cfg},
    )
    assert "alignment" in out
    assert out["alignment"].get("method", "").startswith("opencv_sift_height")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


@pytest.mark.skipif(not _has_cv2, reason="OpenCV not available")
@pytest.mark.parametrize("quarter_turns", [1, 2, 3])
def test_align_finds_a_sample_put_back_turned(quarter_turns: int) -> None:
    """A capture of the same sample turned 90/180/270 deg (as GelSight wear scans come back) is turned back."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(3)
    z = gaussian_filter(rng.standard_normal((240, 240)), 3).astype(np.float32)
    turned = np.rot90(z, quarter_turns).copy()
    for method in ("align_height_maps_sift", "align_height_maps_from_normals"):
        seq = TMDSequence("turned")
        seq.add_frame(z.copy(), timestamp="0")
        seq.add_frame(turned, timestamp="1")
        getattr(seq, method)(reference_index=0, two_pass=True, crop=True)
        a, b = (np.asarray(f, dtype=np.float64) for f in seq.frames)
        assert _corr(a, b) > 0.95, f"{method}: frame not turned back ({_corr(a, b):.3f})"


@pytest.mark.skipif(not _has_cv2, reason="OpenCV not available")
def test_second_pass_keeps_frames_with_wide_borders() -> None:
    """Scans of a wearing sample shifted by up to 15 % and turned up to 1.4 deg: the second pass works on frames the
    first pass warped, whose filled borders must not count as texture (they pulled three of five frames off before)."""
    import cv2
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(5)
    field = gaussian_filter(rng.standard_normal((700, 900)), 2.5).astype(np.float32)
    h, w = 380, 560
    poses = [(0, 0, 0.0), (40, -25, 1.0), (-60, 30, -0.7), (70, 45, 1.4), (-35, -55, -1.2), (85, -40, 0.6)]
    frames = []
    for k, (dx, dy, angle) in enumerate(poses):
        centre = (450 + dx, 350 + dy)
        R = cv2.getRotationMatrix2D(centre, angle, 1.0)
        R[:, 2] += np.array([w / 2 - centre[0], h / 2 - centre[1]])
        f = cv2.warpAffine(field, R, (w, h), flags=cv2.INTER_LINEAR)
        f = np.minimum(f, np.percentile(f, 100 - 3 * k))  # wear: the highest peaks are cut a little more each scan
        frames.append((f + 0.15 * f.std() * gaussian_filter(rng.standard_normal(f.shape), 1)).astype(np.float32))
    for method in ("align_height_maps_sift", "align_height_maps_from_normals"):
        seq = TMDSequence("worn")
        for k, f in enumerate(frames):
            seq.add_frame(f.copy(), timestamp=str(k))
        getattr(seq, method)(reference_index=0, two_pass=True, crop=False)
        aligned = [np.asarray(f, dtype=np.float64) for f in seq.frames]
        for k in range(1, len(aligned)):
            data = (aligned[0] != 0) & (aligned[k] != 0)
            r = _corr(np.where(data, aligned[0], np.nan), np.where(data, aligned[k], np.nan))
            assert r > 0.9, f"{method}: frame {k} lost in the second pass (r = {r:.3f})"
