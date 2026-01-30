# bridge.py
# ------------------------------------------------------------
# 1.5) prompt 텍스트 토큰 + image_token_ids -> input_ids 생성
#      images_seq_mask를 해당 위치에 맞게 삽입
#      forward용 images=[(images_crop, images_ori)] 형태로 패키징
# ------------------------------------------------------------

import os
import torch
from transformers import AutoTokenizer

from utils.config import IMAGE_TOKEN, PROMPT


class Bridge:
    """
    입력:
      - image_pack: DeepseekImageTokenizer.encode_image() 결과 dict
      - prompt: "<image>\\n...."  (반드시 <image> 1개 포함)

    출력(dict):
      - input_ids: (1, L)
      - attention_mask: (1, L)
      - images: [(images_crop, images_ori)]  # batch list 형태
      - images_seq_mask: (1, L) bool
      - images_spatial_crop: (1, 2) long
      - prompt_len: int  (현재는 prompt 전체 길이 = L)
    """

    def __init__(self, model_name="deepseek-ai/DeepSeek-OCR", tokenizer=None):
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        else:
            self.tokenizer = tokenizer

        # BOS id 확보 (없으면 0 fallback)
        self.bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 0

    def _encode_text(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def build_inputs(self, image_pack, prompt):
        if prompt.count(IMAGE_TOKEN) != 1:
            raise ValueError("현재 브릿지는 prompt에 <image>가 정확히 1개인 경우만 지원해.")

        # --- 1) prompt split ---
        before, after = prompt.split(IMAGE_TOKEN)

        before_ids = self._encode_text(before)
        after_ids = self._encode_text(after)

        image_token_ids = image_pack["image_token_ids"].tolist()

        # --- 2) input_ids: [BOS] + before + image_tokens + after ---
        ids = [self.bos_id] + before_ids + image_token_ids + after_ids

        # --- 3) images_seq_mask: image token 위치만 True ---
        mask = (
            [False] +                       # BOS
            [False] * len(before_ids) +
            [True] * len(image_token_ids) +
            [False] * len(after_ids)
        )

        input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)         # (1, L)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)        # (1, L)
        images_seq_mask = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)  # (1, L)

        # --- 4) forward용 images 패키징: list[(crop, ori)] ---
        images_crop, images_ori = image_pack["images"]
        images = [(images_crop, images_ori)]

        images_spatial_crop = image_pack["images_spatial_crop"]  # (1,2)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "images": images,
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": images_spatial_crop,
            "prompt_len": input_ids.shape[1],
        }
