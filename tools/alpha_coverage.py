"""Build optional alpha-test mip masks and report discrete coverage error.

All area filters read the original plane. No corrected level feeds a later one.
Use a grayscale mask or the alpha channel of an LA/RGBA image.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

MAX_BYTE = int(np.iinfo(np.uint8).max)


@dataclass(frozen=True)
class Level:
    index: int
    alpha: np.ndarray
    plain_passes: int
    fitted_passes: int
    scale: float


def _integrate(values: np.ndarray, size: int) -> np.ndarray:
    """Integrate the final axis over equal bins, in integer units of 1 / size."""
    width = values.shape[-1]
    bounds = np.arange(size + 1, dtype=np.int64) * width
    cells, fractions = np.divmod(bounds, size)
    prefix = np.cumsum(values, dtype=np.int64, axis=-1)
    origin = np.zeros_like(prefix[..., :1])
    prefix = np.concatenate((origin, prefix), axis=-1)
    # At the endpoint fraction == 0. Clamp that unused index to the last input.
    areas = prefix[..., cells] * size
    areas += values[..., np.minimum(cells, width - 1)] * fractions
    return np.diff(areas, axis=-1)


def _areas(source: np.ndarray, height: int, width: int) -> np.ndarray:
    """Each output divided by source.size is its exact box mean in byte units."""
    return _integrate(_integrate(source, width).T, height).T


def _quantize(values: np.ndarray, denominator: int) -> np.ndarray:
    return np.minimum((values + denominator // 2) // denominator, MAX_BYTE).astype(np.uint8)


def _fit(areas: np.ndarray, source_size: int, target: int, cutoff: int, index: int) -> Level:
    plain = _quantize(areas, source_size)
    plain_count = int(np.count_nonzero(plain >= cutoff))
    # Compare coverage fractions with a common denominator. Equal areas must move together.
    desired = target * areas.size
    old_gap = abs(plain_count * source_size - desired)
    if not old_gap:
        return Level(index, plain, plain_count, plain_count, 1.0)

    distinct, counts = np.unique(areas[areas > 0], return_counts=True)
    reachable = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts[::-1])))
    gaps = np.abs(reachable * source_size - desired)
    if old_gap == int(gaps.min()):
        return Level(index, plain, plain_count, plain_count, 1.0)
    # Prefer the lower passing count for a tie between two improvements.
    best = int(np.argmin(gaps))
    if best == 0:
        return Level(index, np.zeros_like(plain), plain_count, 0, 0.0)

    # Choose a scale that maps the lowest retained group to cutoff - 0.5.
    # Half-up quantization puts that group exactly on the passing side.
    edge = int(distinct[-best])
    numerator = 2 * cutoff - 1
    fitted = _quantize(areas * numerator, 2 * edge)
    fitted_count = int(np.count_nonzero(fitted >= cutoff))
    if fitted_count != int(reachable[best]):
        raise ArithmeticError("Fitted coverage did not match its discrete target")
    return Level(index, fitted, plain_count, fitted_count, source_size * numerator / (2 * edge))


def mip_levels(alpha: np.ndarray, cutoff: int, levels: int) -> Iterator[Level]:
    """Yield the requested lower levels, one at a time. The base level is excluded."""
    if alpha.ndim != 2 or alpha.size == 0 or alpha.dtype != np.uint8:
        raise ValueError("Expected a non-empty two-dimensional uint8 alpha plane")
    if type(cutoff) is not int or not 1 <= cutoff <= MAX_BYTE:
        raise ValueError("The pass condition is alpha >= cutoff, with cutoff in 1..255")
    h, w = alpha.shape
    if type(levels) is not int or not 1 <= levels < max(h, w).bit_length():
        raise ValueError("Request at least one level and stop at the first 1 x 1 output")
    # Protect the prefix products, fitted values and common-denominator scores.
    largest = max(alpha.size, MAX_BYTE * (2 * MAX_BYTE + 1))
    if alpha.size > int(np.iinfo(np.int64).max) // largest:
        raise ValueError("Alpha plane is too large for exact 64-bit counts")
    target = int(np.count_nonzero(alpha >= cutoff))
    for index in range(1, levels + 1):
        h, w = max(1, h // 2), max(1, w // 2)
        yield _fit(_areas(alpha, h, w), alpha.size, target, cutoff, index)


def export(source: Path, destination: Path, cutoff: int, levels: int) -> None:
    """Write masks and measurements into a fresh directory. Never overwrite an export."""
    with Image.open(source) as image:
        if image.mode == "L":
            alpha = np.array(image)
        elif image.mode in ("RGBA", "LA"):
            alpha = np.array(image.getchannel("A"))
        else:
            raise ValueError("Supply an 8-bit grayscale mask or an image with explicit alpha")
    source_count = int(np.count_nonzero(alpha >= cutoff))
    records = []
    for item in mip_levels(alpha, cutoff, levels):
        if not records:
            destination.mkdir(parents=True, exist_ok=False)
        path = destination / f"alpha-{item.index}.png"
        Image.fromarray(item.alpha).save(path)
        height, width = item.alpha.shape
        records.append({
            "level": item.index, "width": width, "height": height, "cutoff": cutoff,
            "source_passes": source_count, "source_pixels": alpha.size,
            "plain_passes": item.plain_passes, "fitted_passes": item.fitted_passes,
            "scale": item.scale,
        })
    with (destination / "coverage.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="A new output directory")
    parser.add_argument("--cutoff", type=int, required=True, help="Inclusive alpha byte, 1 through 255")
    parser.add_argument("--levels", type=int, required=True, help="Number of lower levels to write")
    args = parser.parse_args()
    try:
        export(args.source, args.destination, args.cutoff, args.levels)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
