"""
=============================================================================
 Step 4: Multi-Head Attention - 여러 관점에서 동시에 바라보기
=============================================================================

이 스크립트에서 배우는 것:
  1. Single Head의 한계와 Multi-Head가 필요한 이유
  2. Multi-Head Attention의 구현 방법
  3. 각 Head가 서로 다른 패턴을 포착하는 것을 시각화

핵심 직관:
  Single-Head는 "하나의 관점"으로만 문맥을 봅니다.
  Multi-Head는 여러 관점으로 동시에 봅니다:
    - Head 1: "문법적 관계" (주어-동사)
    - Head 2: "의미적 관계" (유사한 개념)
    - Head 3: "위치적 관계" (인접한 토큰)
    - Head 4: "지시 관계" (대명사-선행사)

  마치 한 장면을 여러 카메라 각도에서 찍는 것과 같습니다!
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# =============================================================================
# 1. Single Head vs Multi-Head 비교
# =============================================================================

def explain_multi_head():
    """
    Multi-Head Attention의 핵심 아이디어를 설명합니다.
    """
    print("=" * 60)
    print("🔍 Single Head vs Multi-Head")
    print("=" * 60)

    print("""
    ┌─────────────────────────────────────────────────────────┐
    │                Single-Head Attention                     │
    │                                                         │
    │  입력 (64차원) ─→ Q(64) ─┐                              │
    │                  K(64) ─┤─→ Attention ─→ 출력 (64차원)  │
    │                  V(64) ─┘                               │
    │                                                         │
    │  → 하나의 관점으로만 문맥 파악                            │
    └─────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────┐
    │                Multi-Head Attention (4 Heads)            │
    │                                                         │
    │  입력 (64차원) ─→ Head 1: Q(16), K(16), V(16) → out(16)│
    │                ─→ Head 2: Q(16), K(16), V(16) → out(16) │
    │                ─→ Head 3: Q(16), K(16), V(16) → out(16) │
    │                ─→ Head 4: Q(16), K(16), V(16) → out(16) │
    │                                                         │
    │                Concat ─→ [16+16+16+16 = 64] ─→ Linear  │
    │                                                         │
    │  → 4개의 다른 관점으로 동시에 문맥 파악!                  │
    │  → 총 파라미터 수는 Single-Head와 동일!                  │
    └─────────────────────────────────────────────────────────┘
    """)

    # 파라미터 수 비교
    n_embd = 64
    n_head = 4
    head_dim = n_embd // n_head  # 16

    single_params = 4 * n_embd * n_embd  # Q, K, V, Out
    multi_params = 4 * n_embd * n_embd   # 동일! (head_dim × n_head = n_embd)

    print(f"  Single Head: Q({n_embd}×{n_embd}) + K + V + Out = {single_params:,} 파라미터")
    print(f"  Multi Head:  {n_head} × [Q({n_embd}×{head_dim}) + K + V] + Out = {multi_params:,} 파라미터")
    print(f"  → 파라미터 수 동일! 하지만 표현력은 훨씬 풍부!")


# =============================================================================
# 2. Multi-Head Attention 구현
# =============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.

    효율적인 구현: Q, K, V를 한 번에 계산하고 reshape로 head 분리
    (각 head를 별도 Linear로 만드는 것보다 빠름)

    구현 핵심:
      1. Q, K, V를 (B, T, n_head, head_dim)으로 reshape
      2. 각 head에서 독립적으로 attention 수행
      3. 모든 head의 출력을 concat
      4. 최종 linear projection
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        """
        Args:
            n_embd: 전체 임베딩 차원 (예: 64)
            n_head: 어텐션 헤드 수 (예: 4)
            block_size: 최대 시퀀스 길이
            dropout: 드롭아웃 비율
        """
        super().__init__()

        assert n_embd % n_head == 0, \
            f"n_embd({n_embd})는 n_head({n_head})로 나누어 떨어져야 합니다"

        self.n_head = n_head
        self.head_dim = n_embd // n_head  # 각 헤드의 차원
        self.n_embd = n_embd

        # Q, K, V를 한 번에 계산하는 효율적인 방법
        # n_embd → n_embd (= n_head × head_dim)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        # 출력 프로젝션: concat된 head 출력을 결합
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        # 드롭아웃
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal Mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
                 .view(1, 1, block_size, block_size)  # (1, 1, T, T) for broadcasting
        )

    def forward(self, x):
        """
        Args:
            x: (B, T, C) 형태의 입력

        Returns:
            output: (B, T, C)
            attn_weights: (B, n_head, T, T) 각 head의 attention weight
        """
        B, T, C = x.shape

        # =====================================================================
        # Step 1: Q, K, V 계산 후 head 분리
        # =====================================================================
        # (B, T, C) → (B, T, C)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # (B, T, C) → (B, T, n_head, head_dim) → (B, n_head, T, head_dim)
        # transpose를 통해 head 차원을 앞으로 이동
        # → 각 head가 독립적으로 attention을 수행할 수 있게 됨
        Q = Q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # =====================================================================
        # Step 2: Scaled Dot-Product Attention (각 head에서 독립적으로)
        # =====================================================================
        # (B, n_head, T, head_dim) @ (B, n_head, head_dim, T) → (B, n_head, T, T)
        attn_scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)

        # Causal Mask
        attn_scores = attn_scores.masked_fill(
            self.mask[:, :, :T, :T] == 0, float('-inf')
        )

        # Softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Value 가중합
        # (B, n_head, T, T) @ (B, n_head, T, head_dim) → (B, n_head, T, head_dim)
        out = attn_weights @ V

        # =====================================================================
        # Step 3: Head Concat + Output Projection
        # =====================================================================
        # (B, n_head, T, head_dim) → (B, T, n_head, head_dim) → (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 최종 선형 변환
        output = self.out_proj(out)
        output = self.resid_dropout(output)

        return output, attn_weights


# =============================================================================
# 3. Multi-Head Attention 시각화
# =============================================================================

def visualize_multi_head_attention(attn_weights, tokens, n_head):
    """
    각 Head의 Attention 패턴을 나란히 시각화합니다.

    Args:
        attn_weights: (n_head, T, T)
        tokens: 토큰 문자열 리스트
        n_head: 헤드 수
    """
    fig, axes = plt.subplots(1, n_head, figsize=(4 * n_head, 4))

    if n_head == 1:
        axes = [axes]

    for h in range(n_head):
        ax = axes[h]
        weights = attn_weights[h].detach().numpy()

        im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"Head {h+1}", fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)

        if h == 0:
            ax.set_ylabel("Query", fontsize=10)
        ax.set_xlabel("Key", fontsize=10)

        # 값 표시
        T = weights.shape[0]
        for i in range(T):
            for j in range(T):
                val = weights[i, j]
                if val > 0.01:
                    color = "white" if val > 0.5 else "black"
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=7, color=color)

    plt.suptitle("Multi-Head Attention Pattern per Head\n(Random Initialization)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    filename = "04_multi_head_attention.png"
    plt.savefig(filename, dpi=100, bbox_inches="tight")
    print(f"✅ Multi-Head Attention Map이 '{filename}'에 저장되었습니다.")
    plt.close()


# =============================================================================
# 메인: 실행하면 Multi-Head Attention을 시연합니다
# =============================================================================

if __name__ == "__main__":
    from transformers import GPT2Tokenizer

    print("🚀 Step 4: Multi-Head Attention\n")

    # 1) 개념 설명
    explain_multi_head()

    # 2) Multi-Head Attention 생성 및 테스트
    print("\n" + "=" * 60)
    print("🔧 Multi-Head Attention 테스트")
    print("=" * 60)

    n_embd = 64
    n_head = 4
    block_size = 64
    head_dim = n_embd // n_head

    mha = MultiHeadAttention(n_embd, n_head, block_size)

    # 파라미터 수
    total_params = sum(p.numel() for p in mha.parameters())
    print(f"\nMulti-Head Attention 파라미터:")
    print(f"  n_head: {n_head}")
    print(f"  head_dim: {head_dim}")
    print(f"  총 파라미터: {total_params:,}")

    # 3) 실제 텍스트로 테스트
    print("\n" + "=" * 60)
    print("📝 실제 텍스트로 Multi-Head Attention 실행")
    print("=" * 60)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    text = "The cat sat on the mat"
    token_ids = tokenizer.encode(text)
    token_strs = [tokenizer.decode([t]) for t in token_ids]

    print(f"\n텍스트: \"{text}\"")
    print(f"토큰: {token_strs}")

    # 임베딩 → Multi-Head Attention
    embedding = nn.Embedding(tokenizer.vocab_size, n_embd)
    input_ids = torch.tensor([token_ids])
    x = embedding(input_ids)

    mha.eval()
    with torch.no_grad():
        output, attn_weights = mha(x)

    print(f"\n입력 shape:  {x.shape}")
    print(f"출력 shape:  {output.shape}")
    print(f"Attention shape: {attn_weights.shape}  → (batch, n_head, T, T)")

    # 각 head의 attention 패턴 시각화
    visualize_multi_head_attention(attn_weights[0], token_strs, n_head)

    # 4) 핵심 정리
    print(f"""
{'=' * 60}
📋 Step 4 핵심 정리
{'=' * 60}

Multi-Head Attention의 핵심:
  1. 임베딩 차원을 n_head개로 분할 (64 → 4×16)
  2. 각 head가 독립적으로 attention 수행
  3. 결과를 concat하여 원래 차원으로 복원
  4. 최종 linear projection

장점:
  - 다양한 관계 패턴을 동시에 포착
  - 파라미터 수는 Single Head와 동일
  - 병렬 처리로 효율적

Shape 변환 흐름:
  (B, T, 64) → Q/K/V 계산 → (B, T, 64)
  → reshape → (B, 4, T, 16)     [4개 head로 분리]
  → attention → (B, 4, T, 16)
  → concat → (B, T, 64)         [다시 합침]
  → linear → (B, T, 64)         [최종 출력]

다음 단계:
  Attention + FFN + LayerNorm + Residual → Transformer Block
""")
