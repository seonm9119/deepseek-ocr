# image_tokenizer.py
# ------------------------------------------------------------
# DeepSeek-OCR용 "이미지 -> (vision tensors + image token sequence)" 모듈
# ------------------------------------------------------------

import math

import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from utils.config import *



def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num, max_num, image_size, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    w_tiles, h_tiles = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * w_tiles
    target_height = image_size * h_tiles
    blocks = w_tiles * h_tiles

    resized_img = image.resize((target_width, target_height))
    crops = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        crops.append(resized_img.crop(box))

    if use_thumbnail and len(crops) != 1:
        crops.append(image.resize((image_size, image_size)))

    return crops, (w_tiles, h_tiles)


class ImageTransform:
    def __init__(self, mean, std, normalize=True):
        ops = [T.ToTensor()]
        if normalize:
            ops.append(T.Normalize(mean, std))
        self.t = T.Compose(ops)
        self.mean = mean

    def __call__(self, pil_img):
        return self.t(pil_img)


class ImageTokenizer:
    def __init__(self, image_size=IMAGE_SIZE, base_size=BASE_SIZE, patch_size=PATCH_SIZE, downsample_ratio=DOWNSAMPLE_RATIO,
                 crop_mode=True, min_crops=MIN_CROPS, max_crops=MAX_CROPS, image_token_id=128815,
                 mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True):
        
        self.image_size = int(image_size)
        self.base_size = int(base_size)
        self.patch_size = int(patch_size)
        self.downsample_ratio = int(downsample_ratio)
        self.crop_mode = bool(crop_mode)
        self.min_crops = int(min_crops)
        self.max_crops = int(max_crops)
        self.image_token_id = int(image_token_id)

        self.tf = ImageTransform(mean=mean, std=std, normalize=normalize)

    def _build_image_token_sequence(self, w_tiles=1, h_tiles=1):
        num_queries = math.ceil((self.image_size // self.patch_size) / self.downsample_ratio)
        num_queries_base = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)

        # global block
        tokenized_image = ([self.image_token_id] * num_queries_base + [self.image_token_id]) * num_queries_base
        tokenized_image += [self.image_token_id]

        # local tiles block (있는 경우)
        if w_tiles > 1 or h_tiles > 1:
            tokenized_image += (
                ([self.image_token_id] * (num_queries * w_tiles) + [self.image_token_id])
                * (num_queries * h_tiles)
            )

        return tokenized_image

    def encode_image(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")

        image = image.convert("RGB")

        # 1) global view
        global_view = ImageOps.pad(image, (self.base_size, self.base_size), color=(127, 127, 127))
        images_ori = torch.stack([self.tf(global_view)], dim=0)  # (1,3,base,base)

        # 2) local crops (optional)
        if self.crop_mode and (image.size[0] > self.image_size or image.size[1] > self.image_size):
            crops, (w_tiles, h_tiles) = dynamic_preprocess(
                image, min_num=self.min_crops, max_num=self.max_crops, image_size=self.image_size
            )
            images_crop = torch.stack([self.tf(c) for c in crops], dim=0)  # (N,3,img,img)
        else:
            w_tiles, h_tiles = 1, 1
            # 크롭이 없을 때도 shape 유지를 위해 0텐서 하나
            images_crop = torch.zeros((1, 3, self.image_size, self.image_size), dtype=images_ori.dtype)

        images_spatial_crop = torch.tensor([[w_tiles, h_tiles]], dtype=torch.long)  # (1,2)

        # 3) image token sequence + mask
        tok = self._build_image_token_sequence(w_tiles=w_tiles, h_tiles=h_tiles)
        image_token_ids = torch.tensor(tok, dtype=torch.long)  # (L,)
        images_seq_mask = torch.ones((image_token_ids.shape[0],), dtype=torch.bool)  # (L,) all True

        return {
            "images": (images_crop, images_ori),
            "images_spatial_crop": images_spatial_crop,
            "image_token_ids": image_token_ids,
            "images_seq_mask": images_seq_mask,
            "num_image_tokens": int(image_token_ids.shape[0]),
        }
