from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import re


ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = ROOT / "experiments"
OUTPUT_PATH = ROOT / "image.png"

NUM_ROWS = 1
MAX_TILE_W = 520
MAX_TILE_H = 280
PADDING = 16
HEADER_H = 42
ROW_LABEL_W = 130
BG = (245, 248, 252)
TEXT = (34, 45, 62)
CARD_BG = (255, 255, 255)
CARD_BORDER = (210, 221, 236)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_step(path: Path) -> int:
    m = re.search(r"_(\d+)\.[^.]+$", path.name)
    return int(m.group(1)) if m else -1


def collect_model_images(model_dir: Path):
    val_dir = model_dir / "2017Track2" / "val_images"
    if not val_dir.exists():
        return None

    files = [p for p in val_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not files:
        return None

    # key: sample id (e.g., 0801x4), value: list of image relative paths in this sample
    by_sample = {}
    for p in files:
        rel = p.relative_to(val_dir)
        sample_id = rel.parts[0] if len(rel.parts) > 1 else rel.stem
        by_sample.setdefault(sample_id, []).append(rel)

    return {
        "name": model_dir.name,
        "val_dir": val_dir,
        "by_sample": by_sample,
    }


def choose_common_samples(models):
    sample_sets = [set(m["by_sample"].keys()) for m in models]
    common_samples = sorted(set.intersection(*sample_sets))
    if not common_samples:
        return []

    # choose first NUM_ROWS samples (stable) and for each sample pick a common step image with max step
    selected = []
    for sample in common_samples:
        rel_sets = [set(m["by_sample"][sample]) for m in models]
        common_rels = sorted(set.intersection(*rel_sets), key=lambda p: parse_step(Path(p)), reverse=True)
        if not common_rels:
            continue
        selected.append((sample, common_rels[0]))
        if len(selected) >= NUM_ROWS:
            break
    return selected


def get_font(size=18):
    for name in ["DejaVuSans.ttf", "Arial.ttf"]:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def make_canvas(models, selected_rows):
    # infer tile size from first selected image
    first_model = models[0]
    first_rel = selected_rows[0][1]
    first_img = Image.open(first_model["val_dir"] / first_rel).convert("RGB")
    tile_w, tile_h = first_img.size
    scale = min(MAX_TILE_W / tile_w, MAX_TILE_H / tile_h, 1.0)
    tile_w = int(tile_w * scale)
    tile_h = int(tile_h * scale)

    cols = len(models)
    rows = len(selected_rows)

    canvas_w = PADDING + ROW_LABEL_W + PADDING + cols * (tile_w + PADDING)
    canvas_h = PADDING + HEADER_H + rows * (tile_h + PADDING) + PADDING

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    font_header = get_font(20)
    font_label = get_font(17)
    font_small = get_font(15)

    # title
    title = "2017Track2 Validation Image Comparison"
    draw.text((PADDING, 8), title, fill=TEXT, font=font_header)

    # headers
    for c, model in enumerate(models):
        x = PADDING + ROW_LABEL_W + PADDING + c * (tile_w + PADDING)
        y = PADDING + HEADER_H - 24
        draw.text((x + 6, y), model["name"], fill=TEXT, font=font_label)

    # rows
    for r, (sample_id, rel_path) in enumerate(selected_rows):
        y = PADDING + HEADER_H + r * (tile_h + PADDING)

        # row label
        draw.rectangle([PADDING, y, PADDING + ROW_LABEL_W - 12, y + tile_h], fill=(236, 242, 250), outline=CARD_BORDER, width=1)
        draw.text((PADDING + 10, y + 10), f"Sample", fill=TEXT, font=font_small)
        draw.text((PADDING + 10, y + 32), sample_id, fill=TEXT, font=font_small)
        draw.text((PADDING + 10, y + 54), rel_path.name, fill=(75, 90, 110), font=get_font(13))

        for c, model in enumerate(models):
            x = PADDING + ROW_LABEL_W + PADDING + c * (tile_w + PADDING)
            img_path = model["val_dir"] / rel_path
            img = Image.open(img_path).convert("RGB")
            if img.size != (tile_w, tile_h):
                img = img.resize((tile_w, tile_h), Image.BICUBIC)

            card = Image.new("RGB", (tile_w, tile_h), CARD_BG)
            card.paste(img, (0, 0))
            canvas.paste(card, (x, y))
            draw.rectangle([x, y, x + tile_w, y + tile_h], outline=CARD_BORDER, width=1)

    return canvas


def main():
    model_dirs = [p for p in sorted(EXPERIMENTS_DIR.iterdir()) if p.is_dir()]
    models = [collect_model_images(d) for d in model_dirs]
    models = [m for m in models if m is not None]

    if not models:
        raise RuntimeError("No available experiments/*/2017Track2/val_images images found.")

    selected_rows = choose_common_samples(models)
    if not selected_rows:
        raise RuntimeError("No common validation images found across models.")

    canvas = make_canvas(models, selected_rows)
    canvas.save(OUTPUT_PATH)

    print(f"Saved comparison image: {OUTPUT_PATH}")
    print("Models included:", ", ".join([m["name"] for m in models]))
    print("Samples used:", ", ".join([s for s, _ in selected_rows]))


if __name__ == "__main__":
    main()
