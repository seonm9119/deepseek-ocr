#!/usr/bin/env python3
"""
train.jsonl 생성 스크립트
- 이미지와 라벨(.json)은 같은 폴더에 같은 파일명으로 존재한다고 가정.
- 각 줄: {"image": "<절대경로>", "label_path": "<절대경로>"}
"""

import argparse
import json
from pathlib import Path

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def make_train_jsonl(data_dir: str, output: str = "train.jsonl") -> int:
    """data_dir 내 이미지-라벨 쌍을 찾아 jsonl로 저장. 반환값: 저장된 쌍 수."""
    data_path = Path(data_dir).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"디렉터리가 없습니다: {data_path}")

    rows = []
    for img in data_path.iterdir():
        if img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = img.with_suffix(".json")
        if label.is_file():
            rows.append({"image": str(img), "label_path": str(label)})

    rows.sort(key=lambda x: x["image"])

    out_path = Path(output).resolve()
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train.jsonl 생성")
    parser.add_argument("data_dir", help="이미지와 라벨이 있는 디렉터리")
    parser.add_argument("-o", "--output", default="train.jsonl", help="출력 파일 (기본: train.jsonl)")
    args = parser.parse_args()

    n = make_train_jsonl(args.data_dir, args.output)
    print(f"{n}개 쌍 → {args.output}")
