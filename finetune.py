import os
import sys
import io
import contextlib
import logging
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel
from peft import LoraConfig, get_peft_model
from utils.data_pipeline import JsonlOCRDataset, SFTCollator, MODEL_NAME, PROMPT, CROP_MODE, MAX_TARGET_TOKENS
from utils.config import EPOCHS, LR, JSONL_PATH, GPU_ID, OUTPUT_DIR

sys.modules["bitsandbytes"] = None

# Logger 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)




def patch_inplace_masked_scatter(model):
    # Navigate to the inner model through PEFT wrapper
    base = model.base_model.model if hasattr(model, 'base_model') else model
    inner_model = base.model if hasattr(base, 'model') else base
    
    # Find the embedding layer
    embed_layer = None
    if hasattr(inner_model, 'embed_tokens'):
        embed_layer = inner_model.embed_tokens
    elif hasattr(inner_model, 'language_model') and hasattr(inner_model.language_model, 'model'):
        if hasattr(inner_model.language_model.model, 'embed_tokens'):
            embed_layer = inner_model.language_model.model.embed_tokens
    
    if embed_layer is not None:
        def clone_output_hook(module, input, output):
            # Clone to make non-leaf, allowing in-place ops downstream
            return output.clone()
        
        embed_layer.register_forward_hook(clone_output_hook)
        print(f"[patched] Registered clone hook on embedding layer: {type(embed_layer).__name__}")
    else:
        print("[warning] Could not find embedding layer to patch")
        # Fallback: try to find any Embedding layer
        for name, module in inner_model.named_modules():
            if 'embed_tokens' in name or (isinstance(module, torch.nn.Embedding) and 'embed' in name.lower()):
                def clone_output_hook(module, input, output):
                    return output.clone()
                module.register_forward_hook(clone_output_hook)
                print(f"[patched] Registered clone hook on: {name}")
                break



def freeze_vision_parts(model):
    """
    DeepSeek-OCR 구조가 버전에 따라 다를 수 있어서
    이름에 vision/encoder/projector 들어간 파라미터는 보수적으로 freeze.
    """
    for n, p in model.named_parameters():
        if ("vision" in n) or ("encoder" in n) or ("projector" in n):
            p.requires_grad = False


def main():
    if not os.path.exists(JSONL_PATH):
        raise FileNotFoundError(f"jsonl 파일 못 찾음: {JSONL_PATH}")

    print("using jsonl:", JSONL_PATH)
    print("epochs:", EPOCHS)

    # -----------------------
    # 1) Dataset / Collator / DataLoader
    # -----------------------
    ds = JsonlOCRDataset(JSONL_PATH, prompt=PROMPT)
    collator = SFTCollator(
        PROMPT,
        model_name=MODEL_NAME,
        crop_mode=CROP_MODE,
        max_target_tokens=MAX_TARGET_TOKENS,
    )
    dl = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collator, num_workers=0)

    # -----------------------
    # 2) 모델 로드 (fp16)
    # -----------------------
    if not torch.cuda.is_available():
        print("CUDA is not available. Exiting.")
        sys.exit(1)
    
    device = f"cuda:{GPU_ID}"
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=None,
    ).to(device)

    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # -----------------------
    # 3) vision encoder freeze
    # -----------------------
    freeze_vision_parts(model)

    # -----------------------
    # 4) LoRA attach
    # -----------------------
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    patch_inplace_masked_scatter(model)
    model.train()

    # -----------------------
    # 5) Optimizer
    # -----------------------
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR
    )

    # -----------------------
    # 6) Training loop
    # -----------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_loss = float('inf')
    best_model_path = os.path.join(OUTPUT_DIR, "best_model")
    
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        epoch_losses = []
        logger.info(f"===== Starting Epoch {epoch}/{EPOCHS} =====")

        for step, batch in enumerate(dl, start=1):

            # --- batch to device ---
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            images_seq_mask = batch["images_seq_mask"].to(device, non_blocking=True)
            images_spatial_crop = batch["images_spatial_crop"].to(device, non_blocking=True)

            images_cuda = []
            for (crop, ori) in batch["images"]:
                images_cuda.append(
                    (crop.to(device, non_blocking=True),
                     ori.to(device, non_blocking=True))
                )

            # --- forward ---
            with contextlib.redirect_stdout(io.StringIO()):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    images=images_cuda,
                    images_seq_mask=images_seq_mask,
                    images_spatial_crop=images_spatial_crop,
                )
            loss = out.loss

            # --- backward ---
            loss.backward()

            # --- optimizer ---
            opt.step()
            opt.zero_grad(set_to_none=True)

            global_step += 1
            epoch_losses.append(float(loss))
            
            # 로그 출력 (5 step마다)
            if step % 5 == 0 or step == len(dl):
                current_avg = sum(epoch_losses) / len(epoch_losses)
                logger.info(f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(dl)} | Loss: {float(loss):.6f} | Avg Loss: {current_avg:.6f}")

        # --- epoch 평균 loss 계산 ---
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        logger.info(f"Epoch {epoch}/{EPOCHS} completed | Average Loss: {avg_loss:.6f}")

        # --- best model 저장 ---
        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save_pretrained(best_model_path)
            logger.info(f"[SAVED] Best model -> {best_model_path} (loss: {best_loss:.6f})")

        # --- 10 epoch마다 checkpoint 저장 ---
        if epoch % 10 == 0:
            ckpt_path = os.path.join(OUTPUT_DIR, f"checkpoint_epoch_{epoch}")
            model.save_pretrained(ckpt_path)
            logger.info(f"[SAVED] Checkpoint -> {ckpt_path}")

    logger.info("Training finished.")


if __name__ == "__main__":
    main()
