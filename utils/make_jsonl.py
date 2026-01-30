import argparse
import json
from pathlib import Path


def build_jsonl(data_dir, out_path, image_ext):
    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No json files found in {data_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as out_f:
        for json_path in json_files:
            base_name = json_path.stem
            image_path = data_dir / f"{base_name}{image_ext}"

            if not image_path.exists():
                continue

            record = {
                "image": str(image_path),
                "label_path": str(json_path),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build jsonl for DeepSeekOCR finetuning from AIHub OCR labels.")
    parser.add_argument("--data-dir", default="/home/aipim/data/train", help="Directory containing both json and image files.")
    parser.add_argument("--image-ext", default=".png", help="Image file extension (e.g., .jpg, .png).")
    parser.add_argument("--out", default="../train.jsonl", help="Output jsonl path.")
    args = parser.parse_args()

    build_jsonl(Path(args.data_dir), Path(args.out), args.image_ext)


if __name__ == "__main__":
    main()
