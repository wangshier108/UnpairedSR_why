import argparse
from pathlib import Path

import cv2


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bicubic downsample all images under a directory and save to another directory."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Input image root directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output image root directory")
    parser.add_argument(
        "--scale",
        type=float,
        required=True,
        help="Downsample scale factor (>1), e.g. 2/3/4",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively process images in subdirectories",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output images if they already exist",
    )
    return parser.parse_args()


def collect_images(input_dir: Path, recursive: bool):
    if recursive:
        files = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    else:
        files = [p for p in input_dir.glob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    return sorted(files)


def downsample_image(image, scale: float):
    h, w = image.shape[:2]
    out_w = max(1, int(round(w / scale)))
    out_h = max(1, int(round(h / scale)))
    return cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def main():
    args = parse_args()

    if args.scale <= 1:
        raise ValueError("--scale must be greater than 1 for downsampling")

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    image_paths = collect_images(input_dir, args.recursive)
    if not image_paths:
        print("No images found in input directory.")
        return

    processed = 0
    skipped = 0

    for src_path in image_paths:
        rel_path = src_path.relative_to(input_dir)
        dst_path = output_dir / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        if dst_path.exists() and not args.overwrite:
            skipped += 1
            continue

        image = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"[WARN] Failed to read image: {src_path}")
            skipped += 1
            continue

        downsampled = downsample_image(image, args.scale)
        ok = cv2.imwrite(str(dst_path), downsampled)
        if not ok:
            print(f"[WARN] Failed to write image: {dst_path}")
            skipped += 1
            continue

        processed += 1

    print(f"Done. processed={processed}, skipped={skipped}, total={len(image_paths)}")


if __name__ == "__main__":
    main()
