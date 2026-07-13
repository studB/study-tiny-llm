"""
=============================================================================
 Step 2: 임베딩 - 토큰 ID를 벡터로 변환하기
=============================================================================

이 스크립트에서 배우는 것:
  1. 토큰 임베딩: 각 토큰 ID → 고정 차원 벡터 (nn.Embedding)
  2. 위치 임베딩: 토큰의 순서 정보를 벡터로 부여
  3. 두 임베딩을 결합하여 최종 입력을 만드는 과정

핵심 질문:
  "토큰 ID 42와 토큰 ID 100은 얼마나 비슷한 의미일까?"
  → 정수로는 알 수 없지만, 벡터 공간에서는 거리/유사도로 표현 가능!

  "같은 단어라도 문장 처음에 나온 것과 끝에 나온 것은 다를까?"
  → 위치 임베딩이 이 정보를 제공합니다!
=============================================================================
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# =============================================================================
# 1. 토큰 임베딩 (Token Embedding)
# =============================================================================

def demo_token_embedding():
    """
    nn.Embedding이 어떻게 동작하는지 직접 살펴봅니다.

    nn.Embedding은 본질적으로 "룩업 테이블"입니다:
    - vocab_size × n_embd 크기의 행렬
    - 토큰 ID를 인덱스로 사용하여 해당 행(벡터)을 꺼내옴

    예시 (vocab_size=10, n_embd=4):
        임베딩 테이블:
        ID 0: [0.1, 0.3, -0.2, 0.5]
        ID 1: [0.4, -0.1, 0.8, 0.2]
        ...
        ID 9: [-0.3, 0.7, 0.1, -0.4]

        입력 [3, 1, 7] → 테이블에서 3번, 1번, 7번 행을 꺼내옴
    """
    print("=" * 60)
    print("1️⃣  토큰 임베딩 (Token Embedding)")
    print("=" * 60)

    vocab_size = 10   # 간단한 예시: 어휘 크기 10
    n_embd = 4        # 임베딩 차원 4

    # 임베딩 레이어 생성
    token_emb = nn.Embedding(vocab_size, n_embd)

    print(f"\n임베딩 테이블 크기: {vocab_size} × {n_embd}")
    print(f"  → {vocab_size}개의 토큰, 각각 {n_embd}차원 벡터로 표현")
    print(f"\n임베딩 테이블 (학습 전 - 랜덤 초기화):")
    print(token_emb.weight.data)

    # 토큰 ID를 벡터로 변환
    token_ids = torch.tensor([3, 1, 7])  # 3개의 토큰
    embeddings = token_emb(token_ids)

    print(f"\n입력 토큰 ID: {token_ids.tolist()}")
    print(f"출력 임베딩 shape: {embeddings.shape}  → (토큰 수, 임베딩 차원)")
    print(f"\n각 토큰의 임베딩 벡터:")
    for i, tid in enumerate(token_ids):
        print(f"  토큰 {tid.item()} → {embeddings[i].data.tolist()}")

    return token_emb


# =============================================================================
# 2. 위치 임베딩 (Positional Embedding)
# =============================================================================

def demo_positional_embedding():
    """
    위치 임베딩이 필요한 이유와 동작 방식을 살펴봅니다.

    Self-Attention은 본질적으로 순서를 모릅니다!
    "고양이가 쥐를 쫓았다" vs "쥐가 고양이를 쫓았다"
    → 토큰 임베딩만으로는 이 둘을 구분할 수 없음

    위치 임베딩은 각 위치(0, 1, 2, ...)에 고유한 벡터를 부여하여
    토큰의 순서 정보를 모델에 알려줍니다.
    """
    print("\n" + "=" * 60)
    print("2️⃣  위치 임베딩 (Positional Embedding)")
    print("=" * 60)

    block_size = 8  # 최대 시퀀스 길이
    n_embd = 4      # 임베딩 차원

    # 위치 임베딩: 학습 가능한 파라미터
    pos_emb = nn.Embedding(block_size, n_embd)

    print(f"\n위치 임베딩 테이블 크기: {block_size} × {n_embd}")
    print(f"  → 최대 {block_size}개 위치, 각각 {n_embd}차원 벡터")

    # 위치 인덱스 생성: [0, 1, 2, ..., block_size-1]
    positions = torch.arange(block_size)
    pos_embeddings = pos_emb(positions)

    print(f"\n위치 인덱스: {positions.tolist()}")
    print(f"위치 임베딩 shape: {pos_embeddings.shape}")
    print(f"\n각 위치의 임베딩 벡터:")
    for i in range(block_size):
        print(f"  위치 {i} → {pos_embeddings[i].data.tolist()}")

    return pos_emb


# =============================================================================
# 3. 토큰 + 위치 임베딩 결합
# =============================================================================

class Embedding(nn.Module):
    """
    토큰 임베딩 + 위치 임베딩을 결합하는 모듈.

    최종 입력 = 토큰 임베딩 + 위치 임베딩 (element-wise 덧셈)

    이렇게 하면 각 토큰의 벡터에는:
      - "이 토큰이 무엇인가" (토큰 임베딩) +
      - "이 토큰이 어디에 있는가" (위치 임베딩)
    두 가지 정보가 모두 담기게 됩니다.
    """

    def __init__(self, vocab_size, n_embd, block_size, dropout=0.1):
        super().__init__()

        # 토큰 임베딩: 어떤 토큰인지
        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        # 위치 임베딩: 어떤 위치인지
        self.position_embedding = nn.Embedding(block_size, n_embd)

        # 드롭아웃: 과적합 방지 (학습 시 일부 뉴런을 랜덤하게 끔)
        self.dropout = nn.Dropout(dropout)

        self.block_size = block_size

    def forward(self, token_ids):
        """
        Args:
            token_ids: (batch_size, seq_len) 형태의 토큰 ID 텐서

        Returns:
            (batch_size, seq_len, n_embd) 형태의 임베딩 벡터
        """
        B, T = token_ids.shape

        # 토큰 임베딩: (B, T) → (B, T, n_embd)
        tok_emb = self.token_embedding(token_ids)

        # 위치 인덱스 생성: [0, 1, 2, ..., T-1]
        positions = torch.arange(T, device=token_ids.device)

        # 위치 임베딩: (T,) → (T, n_embd) → 브로드캐스팅으로 (B, T, n_embd)
        pos_emb = self.position_embedding(positions)

        # 결합: element-wise 덧셈
        x = tok_emb + pos_emb  # (B, T, n_embd)

        # 드롭아웃 적용
        x = self.dropout(x)

        return x


# =============================================================================
# 4. 임베딩 시각화
# =============================================================================

def visualize_embeddings(embedding_module, tokenizer):
    """
    임베딩 벡터를 시각화하여 각 구성 요소의 역할을 확인합니다.
    """
    print("\n" + "=" * 60)
    print("📊 임베딩 시각화")
    print("=" * 60)

    # 짧은 문장을 토큰화
    text = "The cat sat on"
    token_ids = tokenizer.encode(text)
    token_strs = [tokenizer.decode([t]) for t in token_ids]

    # 배치 차원 추가: (seq_len,) → (1, seq_len)
    input_ids = torch.tensor([token_ids])

    # 임베딩 계산 (드롭아웃 비활성화)
    embedding_module.eval()
    with torch.no_grad():
        # 토큰 임베딩만
        tok_emb = embedding_module.token_embedding(input_ids)
        # 위치 임베딩만
        positions = torch.arange(input_ids.shape[1])
        pos_emb = embedding_module.position_embedding(positions)
        # 결합
        combined = tok_emb + pos_emb

    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 토큰 임베딩 히트맵
    axes[0].imshow(tok_emb[0].numpy(), cmap="RdBu", aspect="auto")
    axes[0].set_title("Token Embedding\n(What?)", fontsize=12)
    axes[0].set_ylabel("Token Position")
    axes[0].set_xlabel("Embedding Dimension")
    axes[0].set_yticks(range(len(token_strs)))
    axes[0].set_yticklabels(token_strs)

    # 위치 임베딩 히트맵
    axes[1].imshow(pos_emb.numpy(), cmap="RdBu", aspect="auto")
    axes[1].set_title("Position Embedding\n(Where?)", fontsize=12)
    axes[1].set_ylabel("Position")
    axes[1].set_xlabel("Embedding Dimension")

    # 결합된 임베딩 히트맵
    axes[2].imshow(combined[0].numpy(), cmap="RdBu", aspect="auto")
    axes[2].set_title("Combined Embedding\n(What + Where)", fontsize=12)
    axes[2].set_ylabel("Token Position")
    axes[2].set_xlabel("Embedding Dimension")
    axes[2].set_yticks(range(len(token_strs)))
    axes[2].set_yticklabels(token_strs)

    plt.tight_layout()
    plt.savefig("02_embedding_visualization.png", dpi=100, bbox_inches="tight")
    print("✅ 시각화가 '02_embedding_visualization.png'에 저장되었습니다.")
    plt.close()


# =============================================================================
# 메인: 실행하면 위의 모든 과정을 순서대로 시연합니다
# =============================================================================

if __name__ == "__main__":
    from transformers import GPT2Tokenizer

    print("🚀 Step 2: 임베딩\n")

    # 1) 토큰 임베딩 데모
    demo_token_embedding()

    # 2) 위치 임베딩 데모
    demo_positional_embedding()

    # 3) 결합 데모
    print("\n" + "=" * 60)
    print("3️⃣  토큰 + 위치 임베딩 결합")
    print("=" * 60)

    # 실제 크기로 Embedding 모듈 생성
    vocab_size = 50257  # GPT-2 어휘 크기
    n_embd = 64         # 임베딩 차원 (CPU용 소형)
    block_size = 64     # 최대 시퀀스 길이

    embedding = Embedding(vocab_size, n_embd, block_size)

    # 파라미터 수 확인
    total_params = sum(p.numel() for p in embedding.parameters())
    print(f"\n임베딩 모듈 파라미터 수:")
    print(f"  토큰 임베딩: {vocab_size} × {n_embd} = {vocab_size * n_embd:,}")
    print(f"  위치 임베딩: {block_size} × {n_embd} = {block_size * n_embd:,}")
    print(f"  합계: {total_params:,}")

    # 가상 입력으로 Forward Pass 테스트
    batch_size = 2
    seq_len = 10
    fake_input = torch.randint(0, vocab_size, (batch_size, seq_len))

    output = embedding(fake_input)
    print(f"\n입력 shape: {fake_input.shape}  → (batch_size, seq_len)")
    print(f"출력 shape: {output.shape}  → (batch_size, seq_len, n_embd)")

    print(f"\n💡 핵심 포인트:")
    print(f"   정수 토큰 ID가 {n_embd}차원의 실수 벡터로 변환되었습니다!")
    print(f"   이 벡터가 Self-Attention의 입력이 됩니다.")

    # 4) 시각화
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    small_embedding = Embedding(vocab_size, 16, block_size)  # 시각화용 작은 차원
    visualize_embeddings(small_embedding, tokenizer)
