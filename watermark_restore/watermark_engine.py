"""Shared OpenCV restoration for the command line and GIMP."""

import cv2 as cv
import numpy as np


GRID_SHAPE = (150, 150)
DIRECTIONS = ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1))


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
    if agreement < 0.8 or shared.mean() < 0.02:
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
