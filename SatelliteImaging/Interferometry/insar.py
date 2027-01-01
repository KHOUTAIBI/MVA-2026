"""Grand Canyon interferometry from the two TerraSAR-X complex images used in TP5."""

import argparse

import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import unwrap_phase


def read_cxs(path):
    pixels = np.fromfile(path, dtype=">i2").reshape(2048, 2048, 2)
    return pixels[:, :, 0].astype("f4") + 1j * pixels[:, :, 1].astype("f4")


def multilook(x):
    return x.reshape(256, 8, 256, 8).mean(axis=(1, 3))


def interferogram(a, b):
    correlation = np.fft.ifft2(np.conj(np.fft.fft2(np.abs(a))) * np.fft.fft2(np.abs(b)))
    shift = np.unravel_index(abs(correlation).argmax(), a.shape)
    b = np.roll(b, tuple(-int(x) for x in shift), axis=(0, 1))
    print("Registration shift", tuple(map(int, shift)))
    theta = np.deg2rad(39.15)
    wavelength, baseline, distance = 0.0311, 46.5, 646000.0
    spacing = 3e8 / (2 * 109.89e6 * np.sin(theta))
    slope = spacing * 4 * np.pi * baseline * np.cos(theta) / (wavelength * distance)
    b = b * np.exp(1j * np.linspace(0, slope * a.shape[1], a.shape[1]))

    def looks(image):
        return multilook(ndi.uniform_filter(image, 10))

    cross = looks(a * b.conj())
    coherence = abs(cross) / np.sqrt(looks(abs(a) ** 2) * looks(abs(b) ** 2) + 1e-12)
    fringe = wavelength * distance * np.sin(theta) / (2 * baseline)
    return np.angle(cross), coherence, fringe


def relative_height(phase, coherence, fringe):
    # Low coherence breaks the surface into two main regions at the river.
    mask = ndi.binary_opening(ndi.gaussian_filter(coherence, 1) < 0.35)
    unwrapped = unwrap_phase(np.ma.array(phase, mask=mask), rng=0).filled(np.nan)
    regions, n = ndi.label(~mask)
    if n < 2:
        raise ValueError("This bank alignment expects two separated canyon walls")
    ids = np.argsort(np.bincount(regions.ravel())[1:])[-2:] + 1
    a, b = (regions == i for i in ids)
    da, ia = ndi.distance_transform_edt(~a, return_indices=True)
    db, ib = ndi.distance_transform_edt(~b, return_indices=True)
    near = mask & (da < 7) & (db < 7)
    if not near.any():
        raise ValueError("No neighbouring banks for phase alignment")
    delta = (unwrapped[tuple(ia)] - unwrapped[tuple(ib)])[near]
    unwrapped[b] += 2 * np.pi * np.rint(np.median(delta) / (2 * np.pi))
    height = -unwrapped * fringe / (2 * np.pi)
    labels, _ = ndi.label(mask)
    river = labels == 1 + np.bincount(labels.ravel())[1:].argmax()
    # Fit the remaining orbital ramp to the low side of the bank elevations.
    bank = (a | b) & ndi.binary_dilation(river, iterations=3)
    y, x = np.nonzero(bank)
    design = np.c_[x, y, np.ones(len(x))]
    z = height[bank]
    weights = np.ones(len(x))
    for _ in range(50):
        w = np.sqrt(weights)
        plane = np.linalg.lstsq(design * w[:, None], z * w, rcond=None)[0]
        residual = z - design @ plane
        weights = np.where(residual > 0, 0.15, 0.85) / np.maximum(abs(residual), 2)
    yy, xx = np.indices(height.shape)
    height -= plane[0] * xx + plane[1] * yy + plane[2]
    return np.where(a | b, height, np.nan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master")
    parser.add_argument("slave")
    args = parser.parse_args()
    phase, coherence, fringe = interferogram(read_cxs(args.master), read_cxs(args.slave))
    print(f"Height per fringe {fringe:.1f} m")
    height = relative_height(phase, coherence, fringe)
    np.savez_compressed("terrain.npz", phase=phase, coherence=coherence, height=height)
