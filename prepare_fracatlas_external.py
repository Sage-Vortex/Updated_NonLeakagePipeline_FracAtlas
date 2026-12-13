
from pathlib import Path
import shutil
import sys

ROOT = Path(r"C:\Users\rajwa\Desktop\DataSets\BoneFracture\Fracatlas")
IMAGE_DIR = ROOT / "test" / "images"
LABEL_DIR = ROOT / "test" / "labels"
OUTPUT_DIR = ROOT / "external_binary"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

FRACTURED_DIR = OUTPUT_DIR / "Fractured"
NORMAL_DIR = OUTPUT_DIR / "Non_fractured"


def main():
    if not IMAGE_DIR.is_dir() or not LABEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Could not find the expected directories:\n"
            f"{IMAGE_DIR}\n{LABEL_DIR}"
        )

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise RuntimeError(f"No images found in {IMAGE_DIR}")

    image_stems = {p.stem for p in images}
    label_stems = {
        p.stem for p in LABEL_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    }

    missing_labels = sorted(image_stems - label_stems)
    if missing_labels:
        print("ERROR: Some images have no matching label files.")
        print("Examples:", ", ".join(missing_labels[:10]))
        print("No images were classified. Check the dataset structure.")
        sys.exit(1)

    fractured = []
    normal = []

    for image_path in images:
        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Unexpected YOLO label format in {label_path}: {line}"
                )
            if parts[0] != "0":
                raise ValueError(
                    f"Unexpected class ID in {label_path}: {parts[0]}"
                )

        if lines:
            fractured.append(image_path)
        else:
            normal.append(image_path)

    print(f"Test images found: {len(images)}")
    print(f"Images with fracture annotations: {len(fractured)}")
    print(f"Images with empty annotation files: {len(normal)}")

    if not fractured or not normal:
        print(
            "\nSTOP: The test split does not contain both label groups. "
            "External binary evaluation needs fractured and non-fractured "
            "examples. Do not calculate classification metrics on this "
            "one-class split."
        )
        sys.exit(2)

    for folder in (FRACTURED_DIR, NORMAL_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        for old_file in folder.iterdir():
            if old_file.is_file():
                old_file.unlink()

    for image_path in fractured:
        shutil.copy2(image_path, FRACTURED_DIR / image_path.name)

    for image_path in normal:
        shutil.copy2(image_path, NORMAL_DIR / image_path.name)

    print("\nPrepared external-validation folders:")
    print(f"Fractured:     {FRACTURED_DIR} ({len(fractured)} images)")
    print(f"Non-fractured: {NORMAL_DIR} ({len(normal)} images)")
    print("\nPreparation complete. No model was trained.")


if __name__ == "__main__":
    main()
