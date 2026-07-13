# 🧠 Self-Attention 학습: TinyStories로 배우는 Transformer

TinyStories 데이터셋을 사용하여 **Self-Attention** 메커니즘을 밑바닥부터 구현하고,
작은 GPT 모델을 학습시키는 교육용 프로젝트입니다.

## 🎯 학습 목표

| 단계 | 파일 | 핵심 개념 |
|------|------|-----------|
| 1 | `01_data_preparation.py` | 텍스트 → 토큰 → 숫자 변환 |
| 2 | `02_embedding.py` | 토큰 임베딩 + 위치 임베딩 |
| 3 | `03_self_attention.py` ⭐ | Q, K, V, Scaled Dot-Product, Causal Mask |
| 4 | `04_multi_head_attention.py` | 여러 관점으로 동시에 주목하기 |
| 5 | `05_transformer_block.py` | Attention + FFN + LayerNorm + Residual |
| 6 | `06_gpt_model.py` | 전체 GPT 모델 조립 |
| 7 | `07_training.py` | 학습 루프 & 텍스트 생성 |

## 🚀 시작하기

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 각 단계를 순서대로 실행
cd notebooks
python 01_data_preparation.py
python 02_embedding.py
python 03_self_attention.py    # ⭐ 핵심!
python 04_multi_head_attention.py
python 05_transformer_block.py
python 06_gpt_model.py
python 07_training.py          # 학습 (CPU ~5-10분)
```

## 📐 모델 사양 (CPU 전용)

| 항목 | 값 |
|------|-----|
| 임베딩 차원 | 64 |
| 어텐션 헤드 | 4 |
| 레이어 수 | 2 |
| 시퀀스 길이 | 64 |
| 학습 데이터 | 1,000개 스토리 |
| 예상 학습 시간 | 5~10분 |

## 📦 기술 스택

- **PyTorch** - 텐서 연산 & 모델 구현
- **HuggingFace Transformers** - GPT-2 토크나이저
- **HuggingFace Datasets** - TinyStories 데이터 로딩
- **Matplotlib** - Attention Map 시각화
