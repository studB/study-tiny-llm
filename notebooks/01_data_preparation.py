"""
=============================================================================
 Step 1: 데이터 준비 - TinyStories 데이터셋 로딩 & 토크나이저
=============================================================================

이 스크립트에서 배우는 것:
  1. HuggingFace에서 TinyStories 데이터셋을 로딩하는 방법
  2. GPT-2 토크나이저가 텍스트를 숫자(토큰 ID)로 변환하는 과정
  3. 토큰 ID ↔ 텍스트 간의 양방향 변환
  4. PyTorch Dataset 클래스를 만들어 학습 데이터를 준비하는 방법

핵심 개념:
  모델은 텍스트를 직접 이해할 수 없습니다.
  텍스트 → 토큰(subword 단위) → 토큰 ID(정수) 로 변환해야 합니다.
  이것이 모든 언어 모델의 첫 번째 단계입니다.
=============================================================================
"""

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer
from datasets import load_dataset


# =============================================================================
# 1. TinyStories 데이터셋 로딩
# =============================================================================

def load_tinystories(num_samples=1000):
    """
    TinyStories 데이터셋을 HuggingFace에서 로딩합니다.

    TinyStories란?
    - 어린이가 이해할 수 있는 수준의 짧은 영어 이야기들
    - GPT-3.5/4가 생성한 합성 데이터
    - 작은 언어 모델도 의미 있는 텍스트를 생성할 수 있음을 보여주기 위한 데이터셋

    Args:
        num_samples: 로딩할 스토리 개수 (CPU 환경이므로 적게)
    """
    print("📚 TinyStories 데이터셋을 로딩합니다...")
    print(f"   (전체 ~2.1M개 중 {num_samples}개만 사용)")

    # streaming=True로 하면 전체를 다운로드하지 않고 필요한 만큼만 가져옴
    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True
    )

    # 필요한 개수만 가져오기
    stories = []
    for i, example in enumerate(dataset):
        if i >= num_samples:
            break
        stories.append(example["text"])

    print(f"✅ {len(stories)}개의 스토리를 로딩했습니다.\n")
    return stories


# =============================================================================
# 2. 토크나이저 이해하기
# =============================================================================

def explore_tokenizer():
    """
    GPT-2 토크나이저가 어떻게 텍스트를 토큰으로 변환하는지 살펴봅니다.

    토크나이저의 핵심:
    - 텍스트를 subword 단위로 분리 (BPE: Byte Pair Encoding)
    - 각 subword에 고유한 정수 ID를 부여
    - 자주 쓰이는 단어는 하나의 토큰, 드문 단어는 여러 토큰으로 분리
    """
    print("=" * 60)
    print("🔤 토크나이저 탐험하기")
    print("=" * 60)

    # GPT-2 토크나이저 로드
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    print(f"\n어휘 크기 (vocab_size): {tokenizer.vocab_size}")
    print(f"  → 토크나이저가 알고 있는 고유한 토큰의 수")

    # 간단한 문장 토크나이즈
    text = "Once upon a time, there was a little girl named Lucy."
    tokens = tokenizer.encode(text)
    token_strings = tokenizer.convert_ids_to_tokens(tokens)

    print(f"\n원본 텍스트: \"{text}\"")
    print(f"토큰 ID:     {tokens}")
    print(f"토큰 문자열: {token_strings}")
    print(f"토큰 개수:   {len(tokens)}")

    # 각 토큰이 어떤 텍스트에 대응하는지 보기
    print(f"\n📋 토큰 상세 매핑:")
    print(f"{'토큰 ID':>10} | {'토큰 문자열':>15} | 디코딩 결과")
    print("-" * 50)
    for tid, tstr in zip(tokens, token_strings):
        decoded = tokenizer.decode([tid])
        print(f"{tid:>10} | {tstr:>15} | \"{decoded}\"")

    # 토큰 → 텍스트 복원
    restored = tokenizer.decode(tokens)
    print(f"\n🔄 복원된 텍스트: \"{restored}\"")
    print(f"   원본과 동일: {text == restored}")

    return tokenizer


# =============================================================================
# 3. PyTorch Dataset 클래스
# =============================================================================

class TinyStoriesDataset(Dataset):
    """
    TinyStories를 PyTorch가 학습에 사용할 수 있는 형태로 만드는 클래스.

    각 스토리를 토큰화하고, 고정 길이(block_size)로 잘라서 반환합니다.

    언어 모델의 학습 방식 (Next Token Prediction):
      입력:  [Once, upon, a, time, there]
      정답:  [upon, a, time, there, was]

      → 각 위치에서 "다음에 올 토큰"을 예측하도록 학습합니다.
    """

    def __init__(self, stories, tokenizer, block_size=64):
        """
        Args:
            stories: 스토리 텍스트 리스트
            tokenizer: GPT-2 토크나이저
            block_size: 입력 시퀀스의 최대 길이 (CPU 환경에서는 64)
        """
        self.block_size = block_size
        self.examples = []

        print(f"📦 데이터셋 구축 중... (block_size={block_size})")

        # 각 스토리를 토큰화하고 block_size+1 길이로 자르기
        # +1인 이유: input(0~T-1)과 target(1~T)으로 나누기 위해
        for story in stories:
            token_ids = tokenizer.encode(story)

            # block_size+1 보다 긴 스토리는 여러 조각으로 나누기
            for i in range(0, len(token_ids) - block_size, block_size):
                chunk = token_ids[i : i + block_size + 1]
                if len(chunk) == block_size + 1:
                    self.examples.append(torch.tensor(chunk, dtype=torch.long))

        print(f"✅ 총 {len(self.examples)}개의 학습 샘플 생성\n")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        """
        하나의 학습 샘플을 반환합니다.

        Returns:
            x: 입력 토큰 (길이 block_size)   → 모델이 보는 것
            y: 정답 토큰 (길이 block_size)   → 모델이 예측해야 할 것

        예시 (block_size=5):
            전체 토큰: [10, 20, 30, 40, 50, 60]
            x (입력):  [10, 20, 30, 40, 50]    ← 위치 0~4
            y (정답):  [20, 30, 40, 50, 60]    ← 위치 1~5 (한 칸 밀림)
        """
        chunk = self.examples[idx]
        x = chunk[:-1]   # 처음부터 마지막 직전까지
        y = chunk[1:]    # 두 번째부터 마지막까지
        return x, y


# =============================================================================
# 메인: 실행하면 위의 모든 과정을 순서대로 시연합니다
# =============================================================================

if __name__ == "__main__":
    print("🚀 Step 1: 데이터 준비\n")

    # 1) 토크나이저 탐험
    tokenizer = explore_tokenizer()

    # 2) 데이터 로딩
    stories = load_tinystories(num_samples=100)  # 데모용으로 100개만

    # 첫 번째 스토리 확인
    print("=" * 60)
    print("📖 첫 번째 스토리 샘플:")
    print("=" * 60)
    print(stories[0][:300])  # 처음 300자만
    print("...\n")

    # 3) Dataset 생성
    dataset = TinyStoriesDataset(stories, tokenizer, block_size=64)

    # 4) 하나의 샘플 확인
    x, y = dataset[0]
    print("=" * 60)
    print("📊 학습 샘플 하나 살펴보기:")
    print("=" * 60)
    print(f"입력 (x) shape: {x.shape}")
    print(f"정답 (y) shape: {y.shape}")
    print(f"\n입력 토큰 ID (처음 10개): {x[:10].tolist()}")
    print(f"정답 토큰 ID (처음 10개): {y[:10].tolist()}")

    print(f"\n입력 텍스트: \"{tokenizer.decode(x[:10])}\"")
    print(f"정답 텍스트: \"{tokenizer.decode(y[:10])}\"")

    print(f"\n💡 핵심 포인트:")
    print(f"   입력의 두 번째 토큰 = 정답의 첫 번째 토큰")
    print(f"   입력[1] = {x[1].item()}, 정답[0] = {y[0].item()}")
    print(f"   → 모델은 각 위치에서 '다음 토큰'을 예측합니다!")
