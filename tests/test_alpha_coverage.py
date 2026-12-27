"""Independent coverage checks on generated arrays. No asset packs required."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import csv
import sys

import numpy as np
from PIL import Image
import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from alpha_coverage import export, mip_levels  # noqa: E402


def reference(alpha, rows, cols):
    """Integrate overlapping source cells with exact fractions."""
    h, w = alpha.shape

    def overlap(i, left, right):
        return max(0, min(i + 1, right) - max(i, left))

    means = []
    for row, col in product(range(rows), range(cols)):
        x0, x1 = Fraction(col * w, cols), Fraction((col + 1) * w, cols)
        y0, y1 = Fraction(row * h, rows), Fraction((row + 1) * h, rows)
        area = sum(int(alpha[y, x]) * overlap(x, x0, x1) * overlap(y, y0, y1)
                   for x in range(w) for y in range(h))
        means.append(area / ((x1 - x0) * (y1 - y0)))
    return means


@pytest.mark.parametrize("shape", [(8, 8), (5, 7), (3, 8), (9, 1), (1, 7), (2, 2)])
@pytest.mark.parametrize("cutoff", [1, 128, 255])
def test_closest_attainable_count_and_exact_box_averages(shape, cutoff):
    source = np.random.default_rng(71).integers(0, 256, shape, dtype=np.uint8)
    source.flat[0] = 0
    source.flat[-1] = 255
    original = source.copy()
    target = int(np.count_nonzero(source >= cutoff))
    levels = max(shape).bit_length() - 1
    values = list(mip_levels(source, cutoff, levels))
    assert len(values) == levels
    for item in values:
        h, w = [max(1, dim // 2 ** item.index) for dim in shape]
        assert item.alpha.shape == (h, w)
        assert item.alpha.dtype == np.uint8
        means = reference(original, h, w)
        raw = sum(v + Fraction(1, 2) >= cutoff for v in means)
        assert item.plain_passes == raw
        available = {0} | {sum(value >= edge for value in means) for edge in set(means) if edge}
        score = lambda passed: abs(passed * original.size - target * h * w)
        assert item.fitted_passes in available
        assert score(item.fitted_passes) == min(map(score, available))
        assert int(np.count_nonzero(item.alpha >= cutoff)) == item.fitted_passes
        if score(raw) == score(item.fitted_passes):
            assert item.scale == 1
        for value, result in zip(means, item.alpha.flat):
            if value == 0:
                assert result == 0
    assert np.array_equal(source, original)


@pytest.mark.parametrize("value", [0, 37, 127, 128, 255])
def test_solid_masks_are_unchanged(value):
    for level in mip_levels(np.full((8, 16), value, np.uint8), 128, 4):
        assert level.scale == 1
        assert np.all(level.alpha == value)


def test_tied_texels_keep_unit_scale():
    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    result = next(mip_levels(mask, 128, 1))
    assert result.plain_passes == result.fitted_passes == 1
    assert result.scale == 1
    assert result.alpha.item() == 128


def test_sparse_edges_at_later_levels_use_original_source():
    source = np.zeros((4, 8), dtype=np.uint8)
    source[:, :2] = 255
    source[:, 3] = 255
    first, second = list(mip_levels(source, 128, 2))
    assert first.plain_passes == 4
    assert second.plain_passes == 1
    assert second.alpha.tolist() == [[191, 0]]


def test_recover_an_opaque_sample():
    source = np.array([[255, 0, 255, 0], [0, 0, 0, 0],
                       [255, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    source[0, 1] = 254
    # Three source passes out of sixteen. One uniquely brighter output cell
    # lies below the threshold until scaled. The closest target is one of four.
    level = next(mip_levels(source, 255, 1))
    assert level.plain_passes == 0 and level.fitted_passes == 1
    assert level.alpha[0, 0] == 255


@pytest.mark.parametrize("cutoff,levels", [(0, 1), (256, 1), (128.0, 1), (128, 0), (1, 3), (1, True)])
def test_invalid_settings(cutoff, levels):
    with pytest.raises(ValueError):
        list(mip_levels(np.zeros((4, 4), dtype=np.uint8), cutoff, levels))


@pytest.mark.parametrize("image", [np.zeros((1, 1, 3), np.uint8), np.zeros((0, 3), np.uint8),
                                   np.zeros((3, 3), np.float32)])
def test_invalid_planes(image):
    with pytest.raises(ValueError):
        list(mip_levels(image, 128, 1))


def test_alpha_channel_export_matches_single_plane_and_never_overwrites(tmp_path):
    alpha = np.arange(64, dtype=np.uint8).reshape(8, 8) * 4
    pixels = np.dstack((255 - alpha, alpha, 255 - alpha, alpha))
    Image.fromarray(pixels).save(tmp_path / "input.png")
    Image.fromarray(alpha).save(tmp_path / "plane.png")
    for prefix in ("input", "plane"):
        export(tmp_path / (prefix + ".png"), tmp_path / prefix, 128, 3)
    for filename in ("alpha-1.png", "alpha-2.png", "alpha-3.png", "coverage.csv"):
        assert (tmp_path / "input" / filename).read_bytes() == (tmp_path / "plane" / filename).read_bytes()
    with (tmp_path / "input/coverage.csv").open(newline="") as fp:
        values = list(csv.DictReader(fp))
    assert len(values) == 3 and values[0]["source_pixels"] == "64"
    with pytest.raises(FileExistsError):
        export(tmp_path / "plane.png", tmp_path / "input", 128, 3)


def test_no_silent_rgb_or_palette_inference(tmp_path):
    for kind in ("RGB", "P"):
        path = tmp_path / (kind + ".png")
        Image.new(kind, (4, 4)).save(path)
        with pytest.raises(ValueError):
            export(path, tmp_path / kind, 128, 1)
        assert not (tmp_path / kind).exists()
