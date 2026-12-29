"""Shared OpenCV restoration for the command line and GIMP."""

import cv2 as cv
import numpy as np
from pathlib import Path
import os
import tempfile


GRID_SHAPE = (150, 150)
DIRECTIONS = ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1))
REFINE_PRESETS = {
    # local blend, opacity cutoff, dilation, median size, flatness ceiling,
    # flatness transition, median blend. Level 2 matches the previous default.
    1: (0.5, 0.04, 1, 5, 16, 10, 0.5),
    2: (1.0, 0.03, 2, 7, 20, 12, 1.0),
    3: (1.0, 0.02, 3, 11, 28, 16, 1.0),
    4: (1.0, 0.012, 5, 15, 40, 25, 1.0),
}


def _validate_profile(alpha, chroma):
    if alpha.ndim != 2 or alpha.shape != chroma.shape:
        raise ValueError("Invalid watermark profile: mask dimensions differ")
    if any(size < 8 or size > 4096 for size in alpha.shape):
        raise ValueError("Invalid watermark profile: grid dimensions are out of range")
    if not np.isfinite(alpha).all() or not np.isfinite(chroma).all():
        raise ValueError("Invalid watermark profile: non-finite mask values")
    if alpha.min() < 0 or alpha.max() > 0.995 or chroma.min() < 0 or chroma.max() > 0.95:
        raise ValueError("Invalid watermark profile: opacity is out of range")


def save_profile(path, alpha, chroma):
    """Store a reusable periodic white-overlay estimate in a compressed NPZ."""
    target = Path(path).expanduser()
    if target.suffix.lower() != ".npz":
        raise ValueError("Watermark profile filename must end in .npz")
    alpha = np.asarray(alpha, dtype=np.float32)
    chroma = np.asarray(chroma, dtype=np.float32)
    _validate_profile(alpha, chroma)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as output:
            temporary = Path(output.name)
            np.savez_compressed(output, version=np.array(1), alpha=alpha, chroma=chroma)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_profile(path):
    """Read and validate a periodic white-overlay estimate without pickle."""
    try:
        with np.load(Path(path).expanduser(), allow_pickle=False) as stored:
            if set(stored.files) != {"version", "alpha", "chroma"} or int(stored["version"]) != 1:
                raise ValueError("Unsupported watermark profile format")
            alpha = stored["alpha"].astype(np.float32)
            chroma = stored["chroma"].astype(np.float32)
        _validate_profile(alpha, chroma)
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise ValueError(f"Could not load watermark profile: {error}") from error
    return alpha, chroma


def detect_grid_shape(image):
    """Find the fundamental horizontal and vertical repeat of an image overlay.

    High-pass filtering suppresses the photograph; linear autocorrelation avoids
    wrapping the right/bottom image edge onto the opposite edge.
    """
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    reduced = cv.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype(np.float32)
    reduced -= cv.GaussianBlur(reduced, (0, 0), 3)
    height, width = reduced.shape
    spectrum = np.fft.rfft2(reduced, s=(2 * height, 2 * width))
    correlation = np.fft.irfft2(spectrum * spectrum.conj(), s=(2 * height, 2 * width))
    correlation = correlation[:height, :width]
    correlation /= (height - np.arange(height))[:, None] * (width - np.arange(width))[None, :]
    correlation /= max(float(correlation[0, 0]), 1e-8)
    full = gray.astype(np.float32)
    full -= cv.GaussianBlur(full, (0, 0), 5)

    def period(profile, length, axis):
        first, end = 16, min(int(length * 0.75), 2048)
        if end <= first + 2:
            raise ValueError("Image is too small to detect a repeating watermark")
        peaks = np.arange(first + 1, end - 1)
        peaks = peaks[(profile[peaks] > profile[peaks - 1]) & (profile[peaks] >= profile[peaks + 1])]
        if not len(peaks):
            raise ValueError("No repeating watermark grid found; enter its spacing manually")
        best = float(profile[peaks].max())
        if best < 0.08:
            raise ValueError("No repeating watermark grid found; enter its spacing manually")
        # A multiple of the fundamental may score slightly higher. Prefer the
        # first strong peak, then refine at full resolution to recover odd sizes.
        coarse = int(peaks[profile[peaks] >= 0.65 * best][0]) * 2
        def score(shift):
            if axis == 1:
                a, b = full[:, :-shift], full[:, shift:]
            else:
                a, b = full[:-shift], full[shift:]
            return float(np.mean(a * b) / max(np.sqrt(np.mean(a * a) * np.mean(b * b)), 1e-8))
        return max(range(max(32, coarse - 2), coarse + 3), key=score)

    return period(correlation[:, 0], height, 0), period(correlation[0], width, 1)


def tiles(image, grid_shape=GRID_SHAPE):
    height, width = image.shape[:2]
    tile_height, tile_width = grid_shape
    rows, cols = height // tile_height, width // tile_width
    channels = image.shape[2:]
    return (
        image[:rows * tile_height, :cols * tile_width]
        .reshape(rows, tile_height, cols, tile_width, *channels)
        .swapaxes(1, 2)
        .reshape(rows * cols, tile_height, tile_width, *channels)
    )


def repeat(tile, shape):
    height, width = shape[:2]
    tile_height, tile_width = tile.shape
    rows = (height + tile_height - 1) // tile_height
    cols = (width + tile_width - 1) // tile_width
    return np.tile(tile, (rows, cols))[:height, :width].copy()


def dilate_tile(tile, radius):
    size = 2 * radius + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    wrapped = cv.copyMakeBorder(tile, radius, radius, radius, radius, cv.BORDER_WRAP)
    return cv.dilate(wrapped, kernel)[radius:-radius, radius:-radius]


def blur_tile(tile, sigma):
    radius = int(np.ceil(4 * sigma))
    wrapped = cv.copyMakeBorder(tile, radius, radius, radius, radius, cv.BORDER_WRAP)
    return cv.GaussianBlur(wrapped, (0, 0), sigma)[radius:-radius, radius:-radius]


def estimate_masks(images, grid_shape=GRID_SHAPE):
    """Estimate the shared white overlay from repeated cells in the marked photos."""
    luma_tiles, contrast_tiles, chroma_tiles = [], [], []
    for image in images:
        image = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)
        luma = image[..., 0].astype(np.float32)
        contrast = (luma - cv.GaussianBlur(luma, (0, 0), 2)) / np.maximum(255 - luma, 30)
        chroma = np.abs(image[..., 1:].astype(np.float32) - 128).mean(axis=2)
        luma_tiles.append(tiles(image[..., 0], grid_shape))
        contrast_tiles.append(tiles(contrast, grid_shape))
        chroma_tiles.append(tiles(chroma, grid_shape))

    contrast = np.concatenate(contrast_tiles)
    tile_height, tile_width = grid_shape
    size = f"{tile_width} × {tile_height} px"
    if len(contrast) < 12:
        raise ValueError(f"Too few complete {size} cells to estimate the watermark")
    first = np.median(contrast[::2], axis=0)
    second = np.median(contrast[1::2], axis=0)
    agreement = np.sum(first * second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-6)
    shared = (first > 0.045) & (second > 0.045)
    if agreement < 0.7 or shared.mean() < 0.02:
        raise ValueError(f"No consistent {size} watermark pattern found")

    # Natural edges vary between cells. Median high-pass contrast isolates the grid.
    core = (np.median(contrast, axis=0) > 0.045).astype(np.uint8)
    near_core = dilate_tile(core, 1)
    halo = dilate_tile(core, 2)
    trusted = 1 - halo.astype(np.float32)
    coverage = np.maximum(blur_tile(trusted, 4), 0.15)

    luma = np.quantile(np.concatenate(luma_tiles), 0.35, axis=0).astype(np.float32)
    chroma = np.concatenate(chroma_tiles).mean(axis=0)
    background = blur_tile(luma * trusted, 4) / coverage
    color_background = blur_tile(chroma * trusted, 4) / coverage
    alpha_luma = ((luma - background) / np.maximum(255 - background, 40)).clip(0, 0.995)
    alpha_luma *= near_core
    color_loss = (1 - chroma / np.maximum(color_background, 1)).clip(0, 0.95) * halo
    # Chroma subsampling spreads the white overlay beyond the luminance strokes.
    alpha_chroma = (0.5 * color_loss + 0.5 * blur_tile(alpha_luma, 1)).clip(0, 0.95)
    return alpha_luma, alpha_chroma


def pattern_signature(image, grid_shape):
    """Normalized repeat template used to check whether two photos share a grid."""
    luma = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)
    contrast = (luma - cv.GaussianBlur(luma, (0, 0), 2)) / np.maximum(255 - luma, 30)
    return np.median(tiles(contrast, grid_shape), axis=0)


def matching_pattern(first, second, grid_shape):
    a = pattern_signature(first, grid_shape)
    b = pattern_signature(second, grid_shape)
    return float(np.sum(a * b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8)) > 0.8


def register_reference(marked, reference):
    """Align a lower-resolution clean copy of the same photograph."""
    height, width = marked.shape[:2]
    reference = cv.resize(reference, (width, height), interpolation=cv.INTER_CUBIC)

    def half_gray(frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        return cv.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)

    criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-7)
    score, warp = cv.findTransformECC(
        half_gray(marked), half_gray(reference), np.eye(2, 3, dtype=np.float32),
        cv.MOTION_AFFINE, criteria, None, 7,
    )
    if score < 0.9:
        raise ValueError(f"Clean reference does not align with the photograph (ECC {score:.3f})")
    warp[:, 2] *= 2
    return cv.warpAffine(
        reference, warp, (width, height), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REFLECT_101,
    )


def calibrate_from_references(pairs, grid_shape):
    """Measure the periodic white overlay from marked/clean image pairs."""
    luma_samples, chroma_samples = [], []
    for marked, clean in pairs:
        marked = tiles(cv.cvtColor(marked, cv.COLOR_BGR2YCrCb), grid_shape).astype(np.float32)
        clean = tiles(cv.cvtColor(clean, cv.COLOR_BGR2YCrCb), grid_shape).astype(np.float32)
        y_gap = 255 - clean[..., 0]
        luma_samples.append(
            (marked[..., 0] - clean[..., 0]) / np.where(y_gap >= 45, y_gap, np.nan)
        )
        chroma = clean[..., 1:] - 128
        chroma_change = clean[..., 1:] - marked[..., 1:]
        chroma_samples.append(
            chroma_change / np.where(np.abs(chroma) > 12, chroma, np.nan)
        )

    if not luma_samples:
        raise ValueError("No photo/clean-reference pairs to calibrate the watermark")
    with np.errstate(invalid="ignore"):
        luma = np.nanmedian(np.concatenate(luma_samples), axis=0)
        chroma = np.nanmedian(np.concatenate(chroma_samples), axis=(0, 3))
    return (
        np.nan_to_num(luma, nan=0).clip(0, 0.995).astype(np.float32),
        np.nan_to_num(chroma, nan=0).clip(0, 0.95).astype(np.float32),
    )


def restore_calibrated(image, luma, chroma, grid_shape):
    """Invert the measured white blend while retaining image detail."""
    if luma.shape != grid_shape:
        target_height, target_width = grid_shape
        luma = cv.resize(luma, (target_width, target_height), interpolation=cv.INTER_AREA)
        chroma = cv.resize(chroma, (target_width, target_height), interpolation=cv.INTER_AREA)
    ycc = cv.cvtColor(image, cv.COLOR_BGR2YCrCb).astype(np.float32)
    luma, chroma = repeat(luma, image.shape), repeat(chroma, image.shape)
    ycc[..., 0] = ((ycc[..., 0] - 255 * luma) / np.maximum(1 - luma, 0.08)).clip(0, 255)
    for index in (1, 2):
        ycc[..., index] = ((ycc[..., index] - 128 * chroma) / np.maximum(1 - chroma, 0.08)).clip(0, 255)
    return cv.cvtColor(np.rint(ycc).astype(np.uint8), cv.COLOR_YCrCb2BGR)


def estimate_blind_opacity(photos, max_cells_per_photo=12):
    """Estimate one white watermark from marked photos, without clean references.

    Each item is (BGR image, (period_y, period_x)). The mean brightness shift
    and the loss of inter-cell contrast give two independent opacity estimates.
    Combining them recovers solid strokes that a high-pass edge mask misses.
    Limit cells per photo so portraits and near-duplicate frames do not dominate.
    """
    if not photos:
        raise ValueError("No photos with the watermark supplied")
    canonical = max((grid for _, grid in photos), key=lambda grid: grid[0] * grid[1])
    if not 0.98 < canonical[0] / canonical[1] < 1.02:
        raise ValueError("Blind estimation currently requires a square watermark grid")

    luma_tiles, contrast_tiles = [], []
    for image, grid in photos:
        if abs(grid[0] / grid[1] - canonical[0] / canonical[1]) > 0.02:
            continue
        luma = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)
        contrast = (luma - cv.GaussianBlur(luma, (0, 0), 2)) / np.maximum(255 - luma, 30)
        luminance = tiles(luma, grid)
        contrast = tiles(contrast, grid)
        if max_cells_per_photo and len(luminance) > max_cells_per_photo:
            indices = np.linspace(0, len(luminance) - 1, max_cells_per_photo).round().astype(int)
            luminance, contrast = luminance[indices], contrast[indices]
        if grid != canonical:
            size = (canonical[1], canonical[0])
            luminance = np.stack([
                cv.resize(cell, size, interpolation=cv.INTER_CUBIC) for cell in luminance
            ])
            contrast = np.stack([
                cv.resize(cell, size, interpolation=cv.INTER_CUBIC) for cell in contrast
            ])
        luma_tiles.append(luminance)
        contrast_tiles.append(contrast)

    luma = np.concatenate(luma_tiles)
    contrast = np.concatenate(contrast_tiles)
    if len(luma) < 12:
        raise ValueError("Too few complete watermark cells for blind estimation")
    mean = luma.mean(axis=0)
    spread = (np.quantile(luma, 0.9, axis=0) - np.quantile(luma, 0.1, axis=0)).astype(np.float32)
    core = (np.median(contrast, axis=0) > 0.045).astype(np.uint8)
    count, labels, stats, _ = cv.connectedComponentsWithStats(core, 8)
    minimum_area = max(4, round(8 * min(canonical) ** 2 / 360**2))
    core = ((labels > 0) & (stats[labels, cv.CC_STAT_AREA] >= minimum_area)).astype(np.uint8)
    radius = max(2, round(min(canonical) / 72))
    support = dilate_tile(core, radius)
    trusted = 1 - support.astype(np.float32)
    sigma = max(4, min(canonical) / 30)
    coverage = np.maximum(blur_tile(trusted, sigma), 0.08)
    background_mean = blur_tile(mean * trusted, sigma) / coverage
    background_spread = blur_tile(spread * trusted, sigma) / coverage
    brightness = ((mean - background_mean) / np.maximum(255 - background_mean, 40)).clip(0, 0.9)
    contrast_loss = (1 - spread / np.maximum(background_spread, 20)).clip(0, 0.9)
    alpha = 0.5 * (brightness + contrast_loss) * support
    return alpha.astype(np.float32), canonical


def restore_blind(image, alpha, grid_shape):
    """Invert the white blend and suppress JPEG noise amplified in its strokes."""
    if alpha.shape != grid_shape:
        alpha = cv.resize(alpha, (grid_shape[1], grid_shape[0]), interpolation=cv.INTER_AREA)
    chroma = cv.GaussianBlur(alpha, (0, 0), min(grid_shape) / 180)
    restored = restore_calibrated(image, alpha, chroma, grid_shape)
    return denoise_watermark_pixels(restored, alpha)


def denoise_watermark_pixels(restored, alpha, grid_shape=None):
    """Suppress inversion-amplified JPEG noise without touching unmarked pixels."""
    if grid_shape is not None and alpha.shape != grid_shape:
        alpha = cv.resize(alpha, (grid_shape[1], grid_shape[0]), interpolation=cv.INTER_AREA)
    # Inversion amplifies JPEG quantization noise by 1 / (1 - alpha).
    # Denoise only the affected pixels; non-local means keeps small edges
    # better than a Gaussian blur at the same useful noise reduction.
    filtered = cv.fastNlMeansDenoisingColored(restored, None, 7, 7, 7, 21)
    weight = repeat((alpha / 0.2).clip(0, 1), restored.shape)[..., None]
    return np.rint(restored * (1 - weight) + filtered * weight).astype(np.uint8)


def refine_residual(image, restored, alpha, grid_shape, level=2, suppressed=None):
    """Reduce remaining logo traces on smooth surfaces without a clean photo.

    Fill smooth regions from nearby uncovered pixels, then attenuate small JPEG
    and text ghosts inside the periodic mask. Local variance protects genuine
    object edges and detailed textures from the second pass.
    """
    if level not in REFINE_PRESETS:
        raise ValueError(f"Refinement level must be 1–4, got {level}")
    local_mix, cutoff, dilation, median_size, flat_max, flat_span, median_mix = REFINE_PRESETS[level]
    if alpha.shape != grid_shape:
        alpha = cv.resize(alpha, (grid_shape[1], grid_shape[0]), interpolation=cv.INTER_AREA)
    if suppressed is None:
        suppressed = suppress_residue(image, restored, alpha, alpha)
    refined = np.rint(restored * (1 - local_mix) + suppressed * local_mix).astype(np.uint8)
    support = blur_tile(dilate_tile((alpha > cutoff).astype(np.uint8), dilation).astype(np.float32), 1)
    support = repeat(support, image.shape)
    luma = cv.cvtColor(refined, cv.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv.GaussianBlur(luma, (0, 0), 5)
    variance = cv.GaussianBlur(luma * luma, (0, 0), 5) - mean * mean
    flat = ((flat_max - np.sqrt(np.maximum(variance, 0))) / flat_span).clip(0, 1)
    weight = (support * flat * median_mix)[..., None]
    filtered = cv.medianBlur(refined, median_size)
    return np.rint(refined * (1 - weight) + filtered * weight).astype(np.uint8)


def restore_adaptive(image, images, grid_shape):
    """Use several matching photos to reduce residue in broad watermark strokes."""
    luma_mask, chroma_mask = estimate_masks(images, grid_shape)
    baseline = restore(image, luma_mask, chroma_mask, "refined")
    if len(images) < 2:
        return baseline

    contrast_tiles, luma_tiles = [], []
    for marked in images:
        luma = cv.cvtColor(marked, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)
        contrast = (luma - cv.GaussianBlur(luma, (0, 0), 2)) / np.maximum(255 - luma, 30)
        contrast_tiles.append(tiles(contrast, grid_shape))
        luma_tiles.append(tiles(luma, grid_shape))

    core = (np.median(np.concatenate(contrast_tiles), axis=0) > 0.045).astype(np.uint8)
    count, labels, stats, _ = cv.connectedComponentsWithStats(core, 8)
    core = ((labels > 0) & (stats[labels, cv.CC_STAT_AREA] >= 12)).astype(np.uint8)
    radius = max(3, round(min(grid_shape) / 45))
    support = dilate_tile(core, radius)
    trusted = 1 - support.astype(np.float32)
    sigma = max(5, min(grid_shape) / 30)
    luma = np.quantile(np.concatenate(luma_tiles), 0.35, axis=0).astype(np.float32)
    background = blur_tile(luma * trusted, sigma) / np.maximum(blur_tile(trusted, sigma), 0.1)
    opacity = ((luma - background) / np.maximum(255 - background, 40)).clip(0, 0.9)
    opacity = cv.GaussianBlur(opacity * support, (0, 0), 0.7)

    # Broad, roughly square components are the marks where the narrow-stroke
    # inpainting leaves the most visible residue. Keep text and crosses on the
    # original restoration path so that their detail is not overcorrected.
    broad = np.zeros_like(core)
    minimum = max(40, min(grid_shape) * 0.15)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if width >= minimum and height >= minimum and 0.5 < width / height < 1.6:
            cv.rectangle(
                broad,
                (max(0, x - radius), max(0, y - radius)),
                (min(broad.shape[1] - 1, x + width + radius),
                 min(broad.shape[0] - 1, y + height + radius)),
                1, -1,
            )

    alpha = repeat(opacity, image.shape)
    marked = image.astype(np.float32)
    inverted = ((marked - 255 * alpha[..., None]) / np.maximum(1 - alpha[..., None], 0.1)).clip(0, 255)
    blend = repeat(broad.astype(np.float32), image.shape) * 0.6
    restored = baseline.astype(np.float32) * (1 - blend[..., None]) + inverted * blend[..., None]
    return np.rint(restored).clip(0, 255).astype(np.uint8)


def restore(image, luma, chroma, method):
    if method == "refined":
        initial = restore(image, luma, chroma, "ycrcb")
        return suppress_residue(image, initial, luma, chroma)
    if method != "ycrcb":
        mask = repeat(dilate_tile((luma > 0.045).astype(np.uint8), 1), image.shape)
        algorithm, radius = (cv.INPAINT_TELEA, 3) if method == "telea" else (cv.INPAINT_NS, 5)
        return cv.inpaint(image, mask, radius, algorithm)

    ycc = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)
    luma, chroma = repeat(luma, image.shape), repeat(chroma, image.shape)
    # Invert the blend at weak edges. Inpaint where inversion amplifies JPEG noise.
    for index, opacity, white, onset, cutoff in (
        (0, luma, 255, 0.022, 0.033),
        (1, chroma, 128, 0.045, 0.07),
        (2, chroma, 128, 0.045, 0.07),
    ):
        channel = ycc[..., index]
        corrected = (channel - white * opacity) / np.maximum(1 - opacity, 0.025)
        corrected = np.rint(corrected).clip(0, 255).astype(np.uint8)
        channel = np.where(opacity > onset, corrected, channel)
        ycc[..., index] = cv.inpaint(channel, (opacity > cutoff).astype(np.uint8), 3, cv.INPAINT_TELEA)

    restored = cv.cvtColor(ycc, cv.COLOR_YCrCb2BGR)
    support = (luma > 0.022) | (chroma > 0.045)
    return np.where(support[..., None], restored, image)


def local_plane(image, trusted, sigma):
    """Fit a color plane using Gaussian-weighted samples outside the watermark."""
    radius = int(3 * sigma)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    gaussian = cv.getGaussianKernel(2 * radius + 1, sigma, cv.CV_32F).ravel()
    first = gaussian * offsets
    second = first * offsets

    def filter_image(values, x=gaussian, y=gaussian):
        return cv.sepFilter2D(values, -1, x, y)

    weight = filter_image(trusted)
    norm = np.maximum(weight, 0.04)
    x_mean = filter_image(trusted, first, gaussian) / norm
    y_mean = filter_image(trusted, gaussian, first) / norm
    xx = filter_image(trusted, second, gaussian) / norm - x_mean**2 + 0.05
    yy = filter_image(trusted, gaussian, second) / norm - y_mean**2 + 0.05
    xy = filter_image(trusted, first, first) / norm - x_mean * y_mean
    det = np.maximum(xx * yy - xy**2, 0.01)[..., None]

    weighted = image * trusted[..., None]
    mu = filter_image(weighted) / norm[..., None]
    x_cov = filter_image(weighted, first, gaussian) / norm[..., None] - mu * x_mean[..., None]
    y_cov = filter_image(weighted, gaussian, first) / norm[..., None] - mu * y_mean[..., None]
    dx = (yy[..., None] * x_cov - xy[..., None] * y_cov) / det
    dy = (xx[..., None] * y_cov - xy[..., None] * x_cov) / det
    prediction = mu - dx * x_mean[..., None] - dy * y_mean[..., None]
    variance = filter_image(weighted * image) / norm[..., None] - mu**2 - dx * x_cov - dy * y_cov
    return prediction, np.sqrt(np.maximum(variance.mean(axis=2), 0)), weight


def directional_neighbor(image, mask, row, col, dx, dy):
    """Find the nearest uncovered sample along one direction."""
    height, width = mask.shape
    indices = np.arange(row.size)
    distance = np.full(row.size, 100, dtype=np.float32)
    colors = np.zeros((row.size, 3), dtype=np.float32)
    for step in range(1, 9):
        y, x = row[indices] + step * dy, col[indices] + step * dx
        inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        indices, y, x = indices[inside], y[inside], x[inside]
        found = mask[y, x] == 0
        colors[indices[found]] = image[y[found], x[found]]
        distance[indices[found]] = step * np.hypot(dx, dy)
        indices = indices[~found]
        if not indices.size:
            break
    return distance, colors


def continue_edges(image, result, mask, texture):
    # Interpolate across narrow gaps when nearby endpoints agree in color.
    row, col = np.nonzero(mask & (texture > 4))
    colors = np.zeros((row.size, 3), dtype=np.float32)
    weight_sum = np.zeros(row.size, dtype=np.float32)
    best = np.full(row.size, np.inf, dtype=np.float32)
    for dx, dy in DIRECTIONS:
        left, a = directional_neighbor(image, mask, row, col, -dx, -dy)
        right, b = directional_neighbor(image, mask, row, col, dx, dy)
        distance = left + right
        penalty = 0.65 * np.abs(a - b).mean(axis=1) + 2.5 * distance
        weight = np.exp(-0.12 * penalty)
        colors += (weight / distance)[:, None] * (right[:, None] * a + left[:, None] * b)
        weight_sum += weight
        best = np.minimum(best, penalty)
    estimate = colors / np.maximum(weight_sum[:, None], 1e-10)
    blend = ((55 - best) / 45).clip(0, 1) * ((texture[row, col] - 4) / 8).clip(0, 1)
    result[row, col] += blend[:, None] * (estimate - result[row, col])


def suppress_residue(image, initial, luma, chroma):
    support = ((luma > 0.022) | (chroma > 0.045)).astype(np.uint8)
    excluded = repeat(dilate_tile(support, 1), image.shape)
    trusted = (1 - excluded).astype(np.float32)
    prediction, texture, coverage = local_plane(image, trusted, 2.5)
    blend = excluded * ((coverage - 0.12) / 0.28).clip(0, 1)
    blend *= ((14 - texture) / 9).clip(0, 1)
    result = initial + (prediction - initial) * blend[..., None]

    # Fade the second pass across the JPEG halo on locally smooth surfaces.
    radius = 7
    wrapped = cv.copyMakeBorder(support, radius, radius, radius, radius, cv.BORDER_WRAP)
    distance = cv.distanceTransform(1 - wrapped, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    halo = (1 - (distance[radius:-radius, radius:-radius] - 1).clip(0, 6) / 6) ** 0.75
    prediction, coarse_texture, coverage = local_plane(image, trusted, 4)
    blend = repeat(halo, image.shape) * ((coverage - 0.09) / 0.26).clip(0, 1)
    blend *= ((10 - coarse_texture) / 7).clip(0, 1)
    result += (prediction - result) * blend[..., None]

    core = ((luma > 0.033) | (chroma > 0.10)).astype(np.uint8)
    continue_edges(image, result, repeat(core, image.shape), texture)
    return np.rint(result).clip(0, 255).astype(np.uint8)
