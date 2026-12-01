"""Restore the 150 px watermark pattern in the supplied JPGs with OpenCV."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from watermark_restore.watermark_engine import dilate_tile, estimate_masks, repeat, restore, suppress_residue, tiles


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "output"
MASKS = RESULTS / "masks"
MASK_CHANNELS = ("luma", "chroma")
PAIRS = {3: 6, 4: 7, 6: 16, 7: 17, 8: 18, 9: 1, 10: 2, 11: 3, 12: 4, 13: 5}
CROPS = {
    2: (780, 12), 3: (740, 255), 5: (460, 360), 6: (375, 27),
    7: (850, 20), 9: (150, 325), 13: (500, 320),
}
METHODS = ("telea", "ns", "ycrcb", "refined")


def read(path, mode=cv.IMREAD_COLOR):
    image = cv.imread(str(path), mode)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return image


def write(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def register(image, reference):
    height, width = image.shape[:2]
    reference = cv.resize(reference, (width, height), interpolation=cv.INTER_CUBIC)

    def half_gray(frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        return cv.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)

    criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-7)
    score, warp = cv.findTransformECC(
        half_gray(image), half_gray(reference), np.eye(2, 3, dtype=np.float32),
        cv.MOTION_AFFINE, criteria, None, 7,
    )
    if score < 0.9:
        raise ValueError(f"Reference alignment failed (ECC {score:.3f})")
    warp[:, 2] *= 2
    return cv.warpAffine(
        reference, warp, (width, height), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REFLECT_101,
    )


def opacity_samples(image, reference):
    # A white overlay raises Y toward 255 and pulls Cr and Cb toward 128.
    marked = tiles(cv.cvtColor(image, cv.COLOR_BGR2YCrCb)).astype(np.float32)
    clean = tiles(cv.cvtColor(reference, cv.COLOR_BGR2YCrCb)).astype(np.float32)
    y_gap = 255 - clean[..., 0]
    chroma = clean[..., 1:] - 128
    chroma_change = clean[..., 1:] - marked[..., 1:]
    return (
        (marked[..., 0] - clean[..., 0]) / np.where(y_gap >= 45, y_gap, np.nan),
        chroma_change / np.where(np.abs(chroma) > 12, chroma, np.nan),
    )


def fit(samples):
    luma, chroma = zip(*samples)
    return (
        np.nanmedian(np.concatenate(luma), axis=0).clip(0, 0.995),
        np.nanmedian(np.concatenate(chroma), axis=(0, 3)).clip(0, 0.95),
    )


def save_masks(luma, chroma, directory=MASKS):
    write(directory / "mask.png", ((luma > 0.022) | (chroma > 0.045)).astype(np.uint8) * 255)
    for name, alpha in zip(MASK_CHANNELS, (luma, chroma)):
        write(directory / f"{name}.png", np.rint(alpha * 65535).astype(np.uint16))


def comparison_tile(image, label, crop):
    x, y = crop
    tile = np.full((258, 300, 3), 245, dtype=np.uint8)
    if image is not None:
        tile[28:] = image[y:y + 230, x:x + 300]
    cv.putText(tile, label, (7, 19), cv.FONT_HERSHEY_SIMPLEX, 0.52, (28, 28, 28), 1, cv.LINE_AA)
    return tile


def compare(refinement):
    references = {}
    samples = {}
    for number, ref_number in PAIRS.items():
        image = read(ROOT / f"photo{number}.jpg")
        clean = read(ROOT / "references" / f"reference{ref_number:02}.jpg")
        references[number] = register(image, clean)
        samples[number] = opacity_samples(image, references[number])

    final_model = fit(samples.values())
    save_masks(*final_model)
    scores = []
    rows = []
    methods = ("ycrcb", "refined") if refinement else METHODS[:-1]
    names = (
        ("Input", "Basic YCrCb", "Refined YCrCb", "Reference") if refinement
        else ("Input", "Telea RGB", "Navier-Stokes RGB", "Basic YCrCb", "Reference")
    )
    for number in range(2, 14):
        image = read(ROOT / f"photo{number}.jpg")
        reference = references.get(number)
        model = final_model if reference is None else fit(
            sample for key, sample in samples.items() if key != number
        )
        if refinement:
            initial = restore(image, *model, "ycrcb")
            variants = [image, initial, suppress_residue(image, initial, *model)]
        else:
            variants = [image, *(restore(image, *model, method) for method in methods)]
        if reference is not None:
            tile = dilate_tile((model[0] > 0.045).astype(np.uint8), 2)
            area = repeat(tile, image.shape).astype(bool)
            target = reference.astype(np.float32)
            regions = (area,)
            if refinement:
                mean = cv.GaussianBlur(target, (0, 0), 2)
                variance = cv.GaussianBlur(target**2, (0, 0), 2) - mean**2
                local_variance = variance.mean(axis=2)
                regions += (area & (local_variance < 3**2), area & (local_variance > 13**2))
            diffs = [np.abs(variant - target).mean(axis=2) for variant in variants]
            errors = [[float(diff[region].mean()) for diff in diffs] for region in regions]
            scores.append(errors)
            print(f"photo{number}: " + "  ".join(f"{error:6.2f}" for error in errors[0]))
        if number in CROPS:
            labels = list(names)
            if reference is None:
                labels[-1] = "No matching reference"
            rows.append(np.hstack([
                comparison_tile(variant, f"{number} | {label}", CROPS[number])
                for variant, label in zip([*variants, reference], labels)
            ]))
    for region_name, errors in zip(("Mean", "Smooth areas", "Edges"), np.mean(scores, axis=0)):
        print(f"{region_name}: " + ", ".join(
            f"{name} {error:.2f}" for name, error in zip(names, errors)
        ))
    write(RESULTS / ("refined-comparison.png" if refinement else "method-comparison.png"), np.vstack(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path, help="Defaults to the supplied photo*.jpg")
    parser.add_argument("--method", choices=METHODS, default="refined")
    parser.add_argument("--compare", action="store_true", help="Rebuild masks and compare with references/")
    parser.add_argument("--auto-mask", action="store_true", help="Estimate masks directly from the input photos")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = args.images or sorted(ROOT.glob("photo*.jpg"))
    if not paths:
        parser.error("Pass at least one photo or place photo*.jpg next to the script")
    if args.compare:
        compare(refinement=args.method == "refined")
    output = args.output or RESULTS / ("restored" if args.method == "refined" else "baseline")
    calibrated = tuple(MASKS / f"{channel}.png" for channel in MASK_CHANNELS)
    if args.auto_mask or not all(path.is_file() for path in calibrated):
        try:
            model = estimate_masks(read(path) for path in paths)
        except ValueError as error:
            parser.error(str(error))
        save_masks(*model, directory=MASKS / "automatic")
    else:
        model = tuple(read(path, cv.IMREAD_UNCHANGED).astype(np.float32) / 65535 for path in calibrated)
    for path in paths:
        image = read(path)
        result = restore(image, *model, args.method)
        write(output / f"{path.stem}.png", result)


if __name__ == "__main__":
    main()
