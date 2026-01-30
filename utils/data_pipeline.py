# data_pipeline.py

import os
import json

import torch
from torch.utils.data import DataLoader
from PIL import Image

from utils.image_tokenizer import ImageTokenizer
from utils.bridge import Bridge
from utils.config import IGNORE_ID, PROMPT, MODEL_NAME, MAX_TARGET_TOKENS, CROP_MODE, MAX_ANNOTATIONS


class JsonlOCRDataset:
    def __init__(self, jsonl_path, prompt, max_annotations=MAX_ANNOTATIONS):
        self.base_dir = os.path.dirname(os.path.abspath(jsonl_path))
        self.jsonl_path = jsonl_path
        self.prompt = prompt
        self.max_annotations = max_annotations
        self.items = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.items.append(json.loads(line))

    def __len__(self):
        return len(self.items)

    def _truncate_annotations(self, label_obj):
        """annotation 개수를 max_annotations로 제한"""
        if self.max_annotations is None or self.max_annotations <= 0:
            return label_obj
        
        if "annotations" in label_obj:
            label_obj["annotations"] = label_obj["annotations"][:self.max_annotations]
        
        return label_obj

    def __getitem__(self, idx):
        obj = self.items[idx]

        img_path = obj["image"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.base_dir, img_path)

        img = Image.open(img_path).convert("RGB")

        # (1) label_path가 있으면 JSON 파일을 읽어서 target 문자열 생성
        if "label_path" in obj:
            lp = obj["label_path"]
            if not os.path.isabs(lp):
                lp = os.path.join(self.base_dir, lp)

            with open(lp, "r", encoding="utf-8") as f:
                label_obj = json.load(f)

            # ✅ annotation 개수 제한
            label_obj = self._truncate_annotations(label_obj)
            target = json.dumps(label_obj, ensure_ascii=False, separators=(",", ":"))

        # (2) target이 직접 들어있으면 그걸 사용
        else:
            target = obj["target"]
            # target이 JSON 문자열이면 파싱 후 제한 적용
            try:
                label_obj = json.loads(target)
                label_obj = self._truncate_annotations(label_obj)
                target = json.dumps(label_obj, ensure_ascii=False, separators=(",", ":"))
            except:
                pass  # JSON이 아니면 그대로 사용

        return {
            "image": img,
            "prompt": self.prompt,
            "target": target,
        }


class SFTCollator:
    """
    batch(List[dict]) -> model forward 입력 dict
    - 이미지: 1번 tokenizer
    - prompt+image token 합치기: 1.5번 bridge
    - labels 생성: prompt 부분 -100, target 부분만 학습
    """

    def __init__(self, prompt_default, model_name, 
                 crop_mode=CROP_MODE, max_target_tokens=MAX_TARGET_TOKENS, add_eos=True):

        self.img_tok = ImageTokenizer(crop_mode=crop_mode)
        self.bridge = Bridge(model_name=model_name)
        self.tokenizer = self.bridge.tokenizer
        self.prompt_default = prompt_default
        self.max_target_tokens = int(max_target_tokens)
        self.add_eos = bool(add_eos)

        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    def __call__(self, batch):
        built = []
        max_len = 0

        for ex in batch:
            img = ex["image"]
            prompt = ex.get("prompt") or self.prompt_default
            target_text = ex["target"]

            # 1) image -> image tokens
            image_pack = self.img_tok.encode_image(img)

            # 1.5) prompt + image tokens
            prompt_pack = self.bridge.build_inputs(image_pack, prompt)

            prompt_ids = prompt_pack["input_ids"][0].tolist()
            prompt_len = prompt_pack["prompt_len"]

            # target tokenize
            tgt_ids = self.tokenizer.encode(target_text, add_special_tokens=False)[: self.max_target_tokens]
            if self.add_eos and self.eos_id is not None:
                tgt_ids = tgt_ids + [self.eos_id]

            # input / labels
            input_ids = prompt_ids + tgt_ids
            labels = [IGNORE_ID] * prompt_len + tgt_ids

            # images_seq_mask 확장
            prompt_mask = prompt_pack["images_seq_mask"][0].tolist()
            images_seq_mask = prompt_mask + [False] * (len(input_ids) - len(prompt_mask))

            built.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": [1] * len(input_ids),
                "images": prompt_pack["images"][0],  # (images_crop, images_ori)
                "images_seq_mask": images_seq_mask,
                "images_spatial_crop": prompt_pack["images_spatial_crop"],  # (1,2)
                "image_token_true_cnt": int(sum(prompt_mask)),  # 디버그용
                "prompt_len": prompt_len,                       # 디버그용
            })
            max_len = max(max_len, len(input_ids))

        # padding (right)
        input_ids_t, labels_t, attn_t, mask_t = [], [], [], []
        images_list, spatial_list = [], []

        for ex in built:
            pad_len = max_len - len(ex["input_ids"])

            input_ids_t.append(torch.tensor(ex["input_ids"] + [self.pad_id] * pad_len, dtype=torch.long))
            labels_t.append(torch.tensor(ex["labels"] + [IGNORE_ID] * pad_len, dtype=torch.long))
            attn_t.append(torch.tensor(ex["attention_mask"] + [0] * pad_len, dtype=torch.long))
            mask_t.append(torch.tensor(ex["images_seq_mask"] + [False] * pad_len, dtype=torch.bool))

            crop, ori = ex["images"]
            ex["images"] = (crop.half(), ori.half())

            images_list.append(ex["images"])                # tuple(crop, ori)
            spatial_list.append(ex["images_spatial_crop"])  # (1,2)

        return {
            "input_ids": torch.stack(input_ids_t, dim=0),           # (B,L)
            "labels": torch.stack(labels_t, dim=0),                 # (B,L)
            "attention_mask": torch.stack(attn_t, dim=0),           # (B,L)
            "images_seq_mask": torch.stack(mask_t, dim=0),          # (B,L)
            "images": images_list,                                  # list[(crop,ori)]
            "images_spatial_crop": torch.cat(spatial_list, dim=0),  # (B,2)
            # 디버그 힌트(첫 샘플 기준)
            "_debug_first_prompt_len": built[0]["prompt_len"] if built else None,
            "_debug_first_image_true_cnt": built[0]["image_token_true_cnt"] if built else None,
        }
