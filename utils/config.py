# Gudam mode
IMAGE_SIZE = 640
BASE_SIZE = 1024
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4

CROP_MODE = True
MIN_CROPS = 1
MAX_CROPS = 9
MAX_TARGET_TOKENS = 4000
MAX_ANNOTATIONS = 80  # 학습 시 최대 annotation 개수


IGNORE_ID = -100
IMAGE_TOKEN = "<image>"
MODEL_NAME = "deepseek-ai/DeepSeek-OCR"

OUTPUT_DIR = "./output"
JSONL_PATH = "./train.jsonl"
EPOCHS = 50
LR = 1e-4
GPU_ID = 0



# 범용 프롬프트: 문서 타입에 독립적, 출력 포맷 명확
PROMPT = f"""<image>
Extract all text fields from this document as structured JSON.
Output format: {{"annotations": [{{"bbox": [x1,y1,x2,y2], "key_id": number, "text": "content", "type": "key"|"value"|"etc", "order": number (for value type only)}}]}}
- bbox: [x1,y1,x2,y2] integer coordinates
- key_id: unique identifier linking key-value pairs
- type: "key" for field labels, "value" for field contents, "etc" for other text
- order: sequence number when multiple values share same key_id (value type only)
Maximum {MAX_ANNOTATIONS} annotations. Include all visible text with accurate bounding boxes."""
