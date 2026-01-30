import argparse
import json
import re
import sys
from pathlib import Path

# Block bitsandbytes import (not using quantization, avoids triton compatibility issues)
sys.modules["bitsandbytes"] = None

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

from utils.image_tokenizer import ImageTokenizer
from utils.data_pipeline import MODEL_NAME, PROMPT
from utils.config import MAX_ANNOTATIONS, MAX_TARGET_TOKENS

# ============================================================================
# POST-PROCESSING
# ============================================================================

def postprocess_output(text: str, img_width: int, img_height: int) -> dict:
    """
    후처리:
    1. malformed JSON에서도 annotation 추출
    2. 이미지 범위 밖 bbox 필터링
    3. 중복 제거 (key_id, order, type 기준)
    4. 최대 개수 제한
    5. bbox 좌표를 int로 변환
    """
    annotations = []
    
    # Step 1: JSON 파싱 시도
    try:
        data = json.loads(text)
        annotations = data.get('annotations', [])
    except json.JSONDecodeError:
        # malformed JSON → regex로 추출
        pattern = r'\{[^{}]*"bbox"\s*:\s*\[[^\]]+\][^{}]*\}'
        matches = re.findall(pattern, text)
        for m in matches:
            try:
                obj = json.loads(m)
                if 'bbox' in obj:
                    annotations.append(obj)
            except:
                continue
    
    # Step 2: bbox 유효성 검사 & int 변환 & 중복 제거
    seen = set()
    valid_annotations = []
    
    for a in annotations:
        bbox = a.get('bbox')
        if not bbox or len(bbox) != 4:
            continue
        
        # bbox를 int로 변환
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        except:
            continue
        
        # 범위 검사 (이미지 크기의 110% 이내만 허용)
        if x1 < 0 or y1 < 0:
            continue
        if x2 > img_width * 1.1 or y2 > img_height * 1.1:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        
        # 중복 검사
        key = (a.get('key_id'), a.get('order', 0), a.get('type', ''), a.get('text', ''))
        if key in seen:
            continue
        seen.add(key)
        
        # bbox 업데이트
        a['bbox'] = [x1, y1, x2, y2]
        valid_annotations.append(a)
        
        # 최대 개수 제한
        if len(valid_annotations) >= MAX_ANNOTATIONS:
            break
    
    return {
        "annotations": valid_annotations,
        "width": img_width,
        "height": img_height
    }


def _to_list(x):
    if x is None:
        return []
    if isinstance(x, int):
        return [x]
    if isinstance(x, (list, tuple)):
        return list(x)
    return list(x)

def _tensor_to_id_list(t):
    if t.dim() == 2:
        ids = t[0].tolist()
    else:
        ids = t.tolist()
    return _to_list(ids)

def build_inputs(tokenizer, img_tokenizer, image, device: str):
    parts = PROMPT.split("<image>")
    if len(parts) != 2:
        raise ValueError(f'PROMPT must contain exactly one "<image>" token. PROMPT={PROMPT!r}')

    left_text, right_text = parts[0], parts[1]

    pack = img_tokenizer.encode_image(image)

    image_token_ids = pack["image_token_ids"]          # (1,N) or (N,)
    image_mask_only = pack["images_seq_mask"]          # (1,N) or (N,)
    images_spatial_crop = pack["images_spatial_crop"]  # tensor
    images_crop, images_ori = pack["images"]           # (crop_tensor, ori_tensor)

    left_ids  = _to_list(tokenizer.encode(left_text,  add_special_tokens=False))
    right_ids = _to_list(tokenizer.encode(right_text, add_special_tokens=False))

    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        raise RuntimeError("tokenizer.bos_token_id is None (unexpected).")

    image_ids_list = _tensor_to_id_list(image_token_ids)

    input_ids_list = [bos_id] + left_ids + image_ids_list + right_ids
    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)

    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

    if image_mask_only.dim() == 2:
        img_mask_list = image_mask_only[0].tolist()
    else:
        img_mask_list = image_mask_only.tolist()
    img_mask_list = _to_list(img_mask_list)

    seq_mask_list = [False] * (1 + len(left_ids)) + img_mask_list + [False] * len(right_ids)
    images_seq_mask = torch.tensor([seq_mask_list], dtype=torch.bool, device=device)

    images = [(
        images_crop.to(device=device, dtype=torch.float16, non_blocking=True),
        images_ori.to(device=device, dtype=torch.float16, non_blocking=True),
    )]
    images_spatial_crop = images_spatial_crop.to(device=device, non_blocking=True)

    return input_ids, attention_mask, images, images_seq_mask, images_spatial_crop


def process_single_image(image_path, model, tokenizer, img_tokenizer, device, gen_kwargs):
    """단일 이미지에 대해 inference 수행"""
    img = Image.open(image_path).convert("RGB")
    
    input_ids, attention_mask, images, images_seq_mask, images_spatial_crop = build_inputs(
        tokenizer, img_tokenizer, img, device
    )

    with torch.no_grad():
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=images,
            images_seq_mask=images_seq_mask,
            images_spatial_crop=images_spatial_crop,
            **gen_kwargs
        )

    gen_only = out_ids[0, input_ids.shape[1]:]
    text = tokenizer.decode(gen_only, skip_special_tokens=True).strip()

    # 출력 파일명 생성: send/type_X/output 폴더에 저장
    img_path = Path(image_path).resolve()
    base_dir = Path(__file__).parent.absolute()
    
    # 이미지 경로에서 type_X 추출
    # 예: /path/to/send/type_1/images/image.png -> send/type_1/output
    img_str = str(img_path)
    type_folder = None
    
    # send/type_X 경로 찾기
    if "send/type_" in img_str:
        parts = img_path.parts
        for i, part in enumerate(parts):
            if part == "send" and i + 1 < len(parts):
                next_part = parts[i + 1]
                if next_part.startswith("type_"):
                    type_folder = next_part
                    break
    
    if type_folder:
        output_dir = base_dir / "send" / type_folder / "output"
    else:
        # type_X를 찾을 수 없으면 send/output 사용
        output_dir = base_dir / "send" / "output"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json_path = output_dir / f"{img_path.stem}.json"

    # 후처리
    img_width, img_height = img.size
    result = postprocess_output(text, img_width, img_height)
    
    # train 데이터 형식에 맞춰 image 필드 추가
    result["image"] = img_path.name
    
    # JSON 저장 (train 형식과 동일하게 compact 형식으로 저장)
    out_json_path.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    
    return {
        "image": str(image_path),
        "output_json": str(out_json_path),
        "annotations_count": len(result['annotations'])
    }


def get_image_files(path):
    """경로에서 이미지 파일 목록 반환 (파일이면 단일, 폴더면 모든 이미지)"""
    path = Path(path)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif', '.webp'}
    
    if path.is_file():
        if path.suffix.lower() in image_extensions:
            return [path]
        else:
            raise ValueError(f"지원하지 않는 이미지 형식: {path.suffix}")
    elif path.is_dir():
        image_files = []
        for ext in image_extensions:
            image_files.extend(path.glob(f"*{ext}"))
            image_files.extend(path.glob(f"*{ext.upper()}"))
        return sorted(image_files)
    else:
        raise FileNotFoundError(f"경로를 찾을 수 없습니다: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="input image path or directory")
    ap.add_argument("--ckpt", default="output/best_model", help="LoRA checkpoint dir (default: output/best_model)")
    args = ap.parse_args()

    # GPU 필수 체크
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPU to run.")
    
    device = "cuda"
    print(f"Using device: {device}")

    # 모델 로드
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    img_tokenizer = ImageTokenizer(crop_mode=True)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=None,
        attn_implementation="flash_attention_2",
    ).to(device)

    model = PeftModel.from_pretrained(model, args.ckpt)
    model.eval()
    print("Model loaded!")

    # 이미지 파일 목록 가져오기
    image_files = get_image_files(args.image)
    if not image_files:
        print(f"이미지 파일을 찾을 수 없습니다: {args.image}")
        return
    
    print(f"Found {len(image_files)} image(s) to process")

    # Generation 설정 (greedy decoding)
    gen_kwargs = dict(
        max_new_tokens=MAX_TARGET_TOKENS,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
    )

    # 각 이미지 처리
    results = []
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {img_path.name}")
        try:
            result = process_single_image(
                img_path, model, tokenizer, img_tokenizer, device, 
                gen_kwargs
            )
            results.append(result)
            print(f"  ✓ Saved: {result['output_json']}")
            print(f"  ✓ Annotations: {result['annotations_count']}")
        except Exception as e:
            print(f"  ✗ Error processing {img_path.name}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n===== SUMMARY =====")
    print(f"Total processed: {len(results)}/{len(image_files)}")
    print(f"Total annotations: {sum(r['annotations_count'] for r in results)}")


if __name__ == "__main__":
    main()
