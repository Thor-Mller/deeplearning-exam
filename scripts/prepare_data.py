"""
Copy the cropped CRACK500 split out of the original download into a flat folder
and zip it, so it is small enough to upload to Google Drive for Colab.

Usage:
    python scripts/prepare_data.py <path/to/extracted/CRACK500> [output_dir]

Result (default output_dir = data/CRACK500):
    data/CRACK500/train.txt, val.txt, test.txt
    data/CRACK500/traincrop/*.jpg|png   (1896 pairs)
    data/CRACK500/valcrop/*.jpg|png     (348 pairs)
    data/CRACK500/testcrop/*.jpg|png    (1124 pairs)
    data/crack500_crops.zip

The original zip nests every folder twice (traincrop/traincrop/...). The list
files assume a single level, so the copy is flattened.
"""
import shutil
import sys
from pathlib import Path

SPLITS = {"train": "traincrop", "val": "valcrop", "test": "testcrop"}


def find_file(src_root, rel_path):
    """Locate a file listed as 'traincrop/x.jpg', allowing the doubled folder."""
    folder, name = rel_path.split("/")
    for candidate in (src_root / folder / name, src_root / folder / folder / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(rel_path)


def main(src_root, out_root="data/CRACK500"):
    src_root, out_root = Path(src_root), Path(out_root)
    for split, folder in SPLITS.items():
        (out_root / folder).mkdir(parents=True, exist_ok=True)
        lines = (src_root / f"{split}.txt").read_text().split("\n")
        pairs = [line.split() for line in lines if line.strip()]
        for img_rel, mask_rel in pairs:
            for rel in (img_rel, mask_rel):
                shutil.copy2(find_file(src_root, rel), out_root / rel)
        shutil.copy2(src_root / f"{split}.txt", out_root / f"{split}.txt")
        print(f"{split}: {len(pairs)} image/mask pairs")

    archive = shutil.make_archive(str(out_root.parent / "crack500_crops"), "zip",
                                  root_dir=out_root.parent, base_dir=out_root.name)
    print(f"Wrote {archive}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        sys.exit(1)
    main(*sys.argv[1:])
