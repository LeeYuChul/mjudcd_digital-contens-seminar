"""
BERT 감성 분석 모델을 ONNX INT8로 양자화하는 스크립트
실행: python quantize_model.py

결과:
  app/model/nlptown-bert-onnx-int8/  폴더에 양자화된 모델 저장
  (638MB → 약 150-160MB, 추론 속도 2-4배 향상)
"""

import os
import sys
from pathlib import Path

# ── 경로 설정 ──
ORIGINAL_DIR = os.path.join("app", "model", "nlptown-bert-multilingual-sentiment")
ONNX_DIR     = os.path.join("app", "model", "nlptown-bert-onnx-int8")
MODEL_ID     = "nlptown/bert-base-multilingual-uncased-sentiment"


def main():
    print("=" * 60)
    print("BERT 감성 모델 ONNX INT8 양자화 시작")
    print("=" * 60)

    # ── Step 1: ONNX FP32 내보내기 ──
    print("\n[1/3] ONNX FP32 형식으로 변환 중...")
    print(f"      소스: {ORIGINAL_DIR} (없으면 HuggingFace Hub에서 다운로드)")

    from optimum.onnxruntime import ORTModelForSequenceClassification

    source = ORIGINAL_DIR if os.path.exists(os.path.join(ORIGINAL_DIR, "config.json")) else MODEL_ID
    model = ORTModelForSequenceClassification.from_pretrained(source, export=True)

    os.makedirs(ONNX_DIR, exist_ok=True)
    model.save_pretrained(ONNX_DIR)
    print(f"      ONNX FP32 저장 완료: {ONNX_DIR}")

    # ── Step 2: INT8 동적 양자화 ──
    print("\n[2/3] INT8 동적 양자화 적용 중...")

    from onnxruntime.quantization import quantize_dynamic, QuantType

    onnx_fp32_path  = os.path.join(ONNX_DIR, "model.onnx")
    onnx_int8_path  = os.path.join(ONNX_DIR, "model_int8.onnx")

    quantize_dynamic(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        weight_type=QuantType.QUInt8,
    )

    # FP32 파일 삭제 (INT8만 유지)
    os.remove(onnx_fp32_path)
    print(f"      INT8 양자화 완료: {onnx_int8_path}")

    # ── Step 3: 결과 확인 ──
    print("\n[3/3] 결과 확인")
    original_mb = sum(
        os.path.getsize(os.path.join(ORIGINAL_DIR, f))
        for f in os.listdir(ORIGINAL_DIR)
        if os.path.isfile(os.path.join(ORIGINAL_DIR, f))
    ) / 1024 / 1024 if os.path.exists(ORIGINAL_DIR) else 0

    onnx_mb = sum(
        os.path.getsize(os.path.join(ONNX_DIR, f))
        for f in os.listdir(ONNX_DIR)
        if os.path.isfile(os.path.join(ONNX_DIR, f))
    ) / 1024 / 1024

    print(f"      원본 모델 크기: {original_mb:.1f} MB")
    print(f"      양자화 모델 크기: {onnx_mb:.1f} MB")
    if original_mb > 0:
        print(f"      압축률: {100 - onnx_mb / original_mb * 100:.1f}% 감소")

    print("\n" + "=" * 60)
    print("완료!")
    print(f"이제 앱이 '{ONNX_DIR}' 의 양자화 모델을 자동으로 사용합니다.")
    print("=" * 60)


if __name__ == "__main__":
    main()
