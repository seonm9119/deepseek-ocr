
# 🧠 DeepSeek-OCR Key–Value Fine-Tuning Portfolio

> **DeepSeek-VL2 기반 OCR 모델을 LoRA 방식으로 직접 파인튜닝하여  
문서 이미지에서 Key–Value 구조 정보를 추출하는 Document-AI 데모 프로젝트**

---

## ⭐ Core Strength

본 프로젝트는 단순 OCR 구현이 아닌,

> **대형 Vision–Language 모델(DeepSeek-OCR)을 직접 파인튜닝하여  
Key–Value 구조 인식을 가능하게 만든 실전 AI 프로젝트입니다.**

### ✅ What I Achieved

- DeepSeek-VL2 Vision–Language 구조 분석
- Vision Encoder 완전 Freeze
- Language Decoder LoRA Fine-tuning
- Key–Value JSON 구조 생성 학습
- Bounding Box + Relation 동시 예측
- 실시간 데모 UI 구현
- OCR 결과 기반 PDF 재렌더링

---

## 🔥 Why This Is Different

| 기존 OCR | 본 프로젝트 |
|--------|--------|
| 텍스트만 인식 | 구조 이해 기반 |
| Rule 기반 파싱 | 모델이 직접 KV 생성 |
| 문서별 예외 처리 | 문서 유형 일반화 |
| 후처리 의존 | End-to-End 추론 |

---

## 🎬 Demo Preview

DeepSeek-OCR을 LoRA 방식으로 파인튜닝하여  
**문서 이미지 → Key–Value 구조 추출 → PDF 재렌더링**까지 가능한  
End-to-End Document AI 데모를 구현했습니다.

---

### 🔹 Key–Value Extraction Demo

> 문서 이미지에서 Key–Value 영역을 자동 인식하고  
> 구조화된 JSON 결과를 실시간으로 확인할 수 있습니다.

![Key-Value Demo](assets/demo_key_value.png)

**Features**

- ✔ Key–Value 자동 추출
- ✔ Bounding box 시각화
- ✔ Field 단위 결과 패널
- ✔ B/L · Invoice · Packing List 대응
- ✔ Fine-tuned DeepSeek-OCR 사용

---

### 🔹 Rendering PDF Generation Demo

> 추출된 JSON 결과를 기반으로  
> **원본 레이아웃을 유지한 PDF 문서 재생성**이 가능합니다.

![PDF Rendering Demo](assets/demo_pdf_rendering.png)

**Features**

- ✔ OCR 결과 기반 PDF 렌더링
- ✔ 원본 문서 레이아웃 유지
- ✔ bbox 좌표 정합성 보존
- ✔ 다운로드 가능한 PDF 생성

---

## 🧠 End-to-End Pipeline

```
Document Image
      ↓
DeepSeek-OCR (Fine-tuned)
      ↓
Key–Value JSON + Bounding Box
      ↓
Layout Rendering Engine
      ↓
Reconstructed PDF
```

---

## ⚙️ Fine-Tuning Configuration

| Item | Value |
|-----|------|
| Base Model | DeepSeek-VL2 |
| Fine-tuning | LoRA (PEFT) |
| Vision Encoder | Frozen |
| LoRA r | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| GPU | RTX 4090 (24GB) |
| Framework | PyTorch 2.6 + Transformers |
| Attention | Flash Attention 2 |

---

## 🏁 Summary

이 프로젝트는 단순 OCR이 아닌,

> **Vision–Language Model을 활용한 문서 구조 이해(Document Understanding)를  
실제로 구현하고 검증한 포트폴리오 프로젝트입니다.**

DeepSeek-OCR을 직접 파인튜닝하여  
실무 문서 자동화 수준의 Key–Value Extraction 데모를 완성했습니다.

---

📌 **Keywords**  
DeepSeek-OCR · Vision-Language Model · LoRA Fine-tuning · Document AI · Key-Value Extraction · OCR Pipeline
