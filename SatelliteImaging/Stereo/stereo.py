"""Four-direction semi-global matching for rectified WorldView-3 image pairs."""

import argparse

import cv2
import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter


def census(image):
    """Encode comparisons to the 24 neighbours in a 5 by 5 window."""
    bits = np.zeros(image.shape, dtype=np.uint32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx or dy:
                bits = (bits << 1) | (np.roll(image, (-dy, -dx), axis=(0, 1)) >= image)
    return bits


@njit
def scan(cost, penalty):
    # Dynamic programming along one scanline. A disparity change of one
    # costs P1 and any larger jump costs P2 = 4 P1.
    n, depth = cost.shape
    path = cost.copy()
    for i in range(1, n):
        prev = path[i - 1]
        lower = prev.min()
        for d in range(depth):
            best = min(prev[d], lower + 4 * penalty)
            if d > 0:
                best = min(best, prev[d - 1] + penalty)
            if d + 1 < depth:
                best = min(best, prev[d + 1] + penalty)
            path[i, d] += best - lower
    return path


def disparity(left, right, low, high, penalty=10):
    a, b = census(left), census(right)
    cost = np.empty((*left.shape, high - low + 1), dtype=np.float32)
    for k, d in enumerate(range(low, high + 1)):
        cost[:, :, k] = np.bitwise_count(a ^ np.roll(b, -d, axis=1))
    # Sum four paths while counting the data term just once.
    total = -3 * cost
    for axis in (0, 1):
        for line, output in zip(cost.swapaxes(0, axis), total.swapaxes(0, axis)):
            output += scan(line, penalty) + scan(line[::-1], penalty)[::-1]
    total = uniform_filter(total, size=(3, 3, 1), mode="constant")
    idx = total.argmin(axis=2)
    rows, cols = np.indices(idx.shape)
    k = idx.clip(1, high - low - 1)
    a, b, c = (total[rows, cols, k + offset] for offset in (-1, 0, 1))
    # Subpixel V fit around interior minima.
    slope = np.maximum(a, c) - b
    offset = np.divide(a - c, 2 * slope, out=np.zeros_like(b), where=(idx == k) & (slope > 0))
    return (low + idx + offset).astype(np.float32)


def reconstruct(left, right, low, high, scale):
    if left.ndim != 2 or left.shape != right.shape or high - low < 2 or scale == 0:
        raise ValueError(
            "Provide two equally sized grayscale images, >=3 disparities and a nonzero scale"
        )
    forward = disparity(left, right, low, high)
    reverse = disparity(right, left, -high, -low)
    rows, cols = np.indices(forward.shape)
    match = cols + np.rint(forward).astype(int)
    valid = (match >= 0) & (match < left.shape[1])
    valid &= np.abs(forward + reverse[rows, match.clip(0, left.shape[1] - 1)]) <= 1
    quantized = np.rint(16 * forward).astype(np.int16)
    quantized[~valid] = -32768
    cv2.filterSpeckles(quantized, -32768, 50, 16)
    forward[quantized == -32768] = np.nan
    height = forward / scale
    return forward, height - np.nanpercentile(height, 20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pair", help="NPZ with rectified grayscale arrays r1, r2 and disparity bounds d"
    )
    parser.add_argument(
        "--pixels-per-metre",
        type=float,
        default=-0.5065,
        help="signed disparity slope at the scene centre",
    )
    args = parser.parse_args()
    with np.load(args.pair) as pair:
        disparity_map, height = reconstruct(
            pair["r1"], pair["r2"], *map(int, pair["d"]), args.pixels_per_metre
        )
    print(f"Consistent pixels {np.isfinite(height).mean():.1%}")
    np.savez_compressed("stereo_result.npz", disparity=disparity_map, height=height)
