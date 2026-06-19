import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import list_matching_files, save_manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Validate dataset layout and create a manifest.csv.")
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--output_csv", default="outputs/logs/manifest.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    records = list_matching_files(args.image_dir, args.mask_dir)
    save_manifest(records, args.output_csv)
    print(f"Images: {len(records)}")
    print(f"Masks: {len(records)}")
    print(f"Manifest saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
