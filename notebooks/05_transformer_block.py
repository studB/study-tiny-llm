"""
=============================================================================
 Step 5: Transformer Block - Attention 이후의 나머지 구성요소
=============================================================================

이 스크립트에서 배우는 것:
  1. Feed-Forward Network (FFN): 비선형 변환
  2. Layer Normalization: 학습 안정화
  3. Residual Connection: 그래디언트 흐름 보장
  4. 전체 Transformer Block 조립

핵심 직관:
  Attention만으로는 부족합니다!

  Attention = "어떤 토큰에 주목할지" (정보 선택)
  FFN       = "선택한 정보를 어떻게 변환할지" (정보 처리)
  LayerNorm = "값의 범위를 안정적으로 유지" (학습 안정화)
  Residual  = "원래 정보도 보존" (그래디언트 흐름)

  이 네 가지가 합쳐져야 비로소 하나의 완전한 Transformer Block!
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Feed-Forward Network (FFN)
# =============================================================================

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    구조: Linear → GELU → Linear → Dropout

    Attention이 "어떤 정보에 주목할지"를 결정했다면,
    FFN은 그 정보를 "비선형 변환"하여 더 풍부한 표현을 만듭니다.

    왜 중간에 4배로 확장할까?
    → 높은 차원에서 비선형 변환을 하면 더 복잡한 패턴을 학습 가능
    → 다시 원래 차원으로 축소하여 정보를 압축
    """

    def __init__(self, n_embd, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            # 확장: n_embd → 4 * n_embd
            nn.Linear(n_embd, 4 * n_embd),
            # 활성화 함수: GELU (ReLU보다 부드러운 비선형성)
            nn.GELU(),
            # 축소: 4 * n_embd → n_embd
            nn.Linear(4 * n_embd, n_embd),
            # 드롭아웃
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        Args:
            x: (B, T, n_embd)
        Returns:
            (B, T, n_embd)
        """
        return self.net(x)


# =============================================================================
# 2. Layer Normalization 이해하기
# =============================================================================

def demo_layer_norm():
    """
    Layer Normalization이 왜 필요하고 어떻게 동작하는지 보여줍니다.

    Batch Norm vs Layer Norm:
    - Batch Norm: 배치 방향으로 정규화 (배치 크기에 의존)
    - Layer Norm: 각 샘플의 feature 방향으로 정규화 (배치 크기 무관!)
      → NLP에서는 시퀀스 길이가 가변적이므로 Layer Norm이 적합
    """
    print("=" * 60)
    print("📐 Layer Normalization 이해하기")
    print("=" * 60)

    # 예시: 2개 토큰, 4차원 임베딩
    x = torch.tensor([
        [100.0, 0.1, -50.0, 200.0],   # 토큰 1: 값의 범위가 매우 넓음
        [0.001, 0.002, 0.003, 0.004],  # 토큰 2: 값이 매우 작음
    ])

    print(f"\n정규화 전:")
    print(f"  토큰 1: {x[0].tolist()}")
    print(f"    평균={x[0].mean():.2f}, 표준편차={x[0].std():.2f}")
    print(f"  토큰 2: {x[1].tolist()}")
    print(f"    평균={x[1].mean():.4f}, 표준편차={x[1].std():.4f}")
    print(f"  → 두 토큰의 스케일이 완전히 다름! 학습이 불안정해짐")

    # Layer Normalization 적용
    ln = nn.LayerNorm(4)  # 마지막 차원(4)에 대해 정규화
    x_norm = ln(x)

    print(f"\n정규화 후:")
    print(f"  토큰 1: {[f'{v:.4f}' for v in x_norm[0].tolist()]}")
    print(f"    평균={x_norm[0].mean():.6f}, 표준편차={x_norm[0].std(correction=0):.4f}")
    print(f"  토큰 2: {[f'{v:.4f}' for v in x_norm[1].tolist()]}")
    print(f"    평균={x_norm[1].mean():.6f}, 표준편차={x_norm[1].std(correction=0):.4f}")
    print(f"  → 각 토큰이 평균≈0, 표준편차≈1로 정규화됨!")
    print(f"  → 학습 가능한 gamma(스케일)와 beta(시프트) 파라미터가 추가됨")

    return ln


# =============================================================================
# 3. Residual Connection 이해하기
# =============================================================================

def demo_residual_connection():
    """
    Residual Connection (잔차 연결)의 핵심 아이디어를 보여줍니다.

    일반 연결: output = F(x)
    잔차 연결: output = x + F(x)

    왜 필요한가?
    1. 그래디언트 소실 방지: 깊은 네트워크에서 그래디언트가 사라지는 것을 방지
    2. 학습 용이성: F(x)가 "원래 입력에서 얼마나 변해야 하는지"만 학습하면 됨
    3. 정보 보존: 원래 정보가 그대로 다음 층으로 전달됨
    """
    print("\n" + "=" * 60)
    print("🔗 Residual Connection 이해하기")
    print("=" * 60)

    print("""
    일반 연결:
      x → [F] → F(x)
      → 층이 깊어질수록 원래 정보가 사라질 수 있음

    잔차 연결:
      x ──────────────┐
      │               │
      └──→ [F] ──→ (+) ──→ x + F(x)
      → 원래 정보(x)가 항상 보존됨!
      → F(x)는 "변화량"만 학습하면 됨

    Transformer에서의 적용:
      x ──────────────────────┐
      │                       │
      └──→ [LayerNorm] ──→ [Attention] ──→ (+) ──→ output
    """)

    # 간단한 데모
    x = torch.randn(1, 4, 8)  # 입력

    # 잔차 연결 없이
    layer = nn.Linear(8, 8)
    without_residual = layer(x)

    # 잔차 연결 있이
    with_residual = x + layer(x)

    print(f"  입력 norm:         {x.norm():.4f}")
    print(f"  잔차 연결 없이 norm: {without_residual.norm():.4f}")
    print(f"  잔차 연결 있이 norm: {with_residual.norm():.4f}")
    print(f"  → 잔차 연결이 입력의 크기를 유지하는 데 도움!")


# =============================================================================
# 4. Multi-Head Attention (Step 4에서 가져옴)
# =============================================================================

class MultiHeadAttention(nn.Module):
    """Multi-Head Causal Self-Attention (Step 4에서 구현한 것과 동일)"""

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0

        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.n_embd = n_embd

        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
                 .view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        B, T, C = x.shape

        Q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        attn_scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn_scores = attn_scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        output = self.out_proj(out)
        output = self.resid_dropout(output)

        return output, attn_weights


# =============================================================================
# 5. Transformer Block 조립
# =============================================================================

class TransformerBlock(nn.Module):
    """
    하나의 Transformer Block.

    구조 (Pre-Norm 방식):
      x ─→ LayerNorm ─→ Multi-Head Attention ─→ (+) ─→ LayerNorm ─→ FFN ─→ (+) ─→ output
      │                                          ↑   │                       ↑
      └──────────────────────────────────────────┘   └──────────────────────┘
                    Residual Connection                  Residual Connection

    Pre-Norm vs Post-Norm:
    - Post-Norm (원래 논문): Attention → Add → LayerNorm
    - Pre-Norm (GPT 등):   LayerNorm → Attention → Add
    - Pre-Norm이 학습이 더 안정적이어서 현대 모델에서 주로 사용
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()

        # Layer Normalization (Pre-Norm)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

        # Multi-Head Attention
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)

        # Feed-Forward Network
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x):
        """
        Args:
            x: (B, T, n_embd)
        Returns:
            output: (B, T, n_embd)
            attn_weights: (B, n_head, T, T)
        """
        # Sub-block 1: LayerNorm → Multi-Head Attention → Residual Add
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out  # Residual Connection!

        # Sub-block 2: LayerNorm → FFN → Residual Add
        x = x + self.ffn(self.ln2(x))  # Residual Connection!

        return x, attn_weights


# =============================================================================
# 메인: 실행하면 Transformer Block의 모든 구성요소를 시연합니다
# =============================================================================

if __name__ == "__main__":
    print("🚀 Step 5: Transformer Block\n")

    # 1) Layer Normalization 데모
    demo_layer_norm()

    # 2) Residual Connection 데모
    demo_residual_connection()

    # 3) Feed-Forward Network 데모
    print("\n" + "=" * 60)
    print("🧠 Feed-Forward Network")
    print("=" * 60)

    n_embd = 64
    ffn = FeedForward(n_embd)

    total_params = sum(p.numel() for p in ffn.parameters())
    print(f"\nFFN 구조: {n_embd} → {4*n_embd} → {n_embd}")
    print(f"FFN 파라미터 수: {total_params:,}")
    print(f"  Linear1: {n_embd}×{4*n_embd} + {4*n_embd} (bias) = {n_embd*4*n_embd + 4*n_embd:,}")
    print(f"  Linear2: {4*n_embd}×{n_embd} + {n_embd} (bias) = {4*n_embd*n_embd + n_embd:,}")

    x = torch.randn(2, 10, n_embd)
    out = ffn(x)
    print(f"\n입력 shape: {x.shape}")
    print(f"출력 shape: {out.shape}  → 차원이 보존됨!")

    # 4) Transformer Block 테스트
    print("\n" + "=" * 60)
    print("🏗️ Transformer Block 조립 & 테스트")
    print("=" * 60)

    n_head = 4
    block_size = 64

    block = TransformerBlock(n_embd, n_head, block_size)

    # 파라미터 수 분석
    attn_params = sum(p.numel() for p in block.attn.parameters())
    ffn_params = sum(p.numel() for p in block.ffn.parameters())
    ln_params = sum(p.numel() for p in block.ln1.parameters()) + \
                sum(p.numel() for p in block.ln2.parameters())
    total_params = sum(p.numel() for p in block.parameters())

    print(f"\nTransformer Block 파라미터 분석:")
    print(f"  Multi-Head Attention: {attn_params:,}")
    print(f"  Feed-Forward Network: {ffn_params:,}")
    print(f"  Layer Normalization:  {ln_params:,}")
    print(f"  ─────────────────────────")
    print(f"  합계:                 {total_params:,}")
    print(f"\n  → FFN이 Attention보다 파라미터가 많음! (4배 확장 때문)")

    # Forward pass 테스트
    x = torch.randn(2, 10, n_embd)
    block.eval()
    with torch.no_grad():
        output, attn_weights = block(x)

    print(f"\n입력 shape:  {x.shape}")
    print(f"출력 shape:  {output.shape}")
    print(f"Attention shape: {attn_weights.shape}")
    print(f"  → 입력과 출력의 shape가 동일!")
    print(f"  → 여러 Block을 쌓을 수 있는 이유!")

    # 5) 핵심 정리
    print(f"""
{'=' * 60}
📋 Step 5 핵심 정리
{'=' * 60}

Transformer Block = Attention + FFN + LayerNorm + Residual

데이터 흐름:
  x → LN → MHA → (+x) → LN → FFN → (+) → output

각 구성요소의 역할:
  ┌─────────────────────────────────────────────────┐
  │ Multi-Head Attention: 문맥 정보 수집 (어디를 볼지) │
  │ Feed-Forward Network: 정보 변환 (어떻게 처리할지)  │
  │ Layer Normalization:  값 범위 안정화               │
  │ Residual Connection:  원래 정보 보존 + 그래디언트   │
  └─────────────────────────────────────────────────┘

핵심: 입력과 출력의 shape가 동일 (B, T, n_embd)
  → 블록을 N개 쌓으면 점점 더 깊은 문맥 이해 가능!

다음 단계:
  이 Block을 N개 쌓고 + Embedding + Output Head → 완전한 GPT 모델!
""")
