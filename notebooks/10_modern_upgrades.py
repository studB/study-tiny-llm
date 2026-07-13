"""
=============================================================================
 Step 10: Modern Upgrades - GPT-2에서 LLaMA로의 3가지 핵심 변경
=============================================================================

이 스크립트에서 배우는 것:
  1. RoPE (Rotary Position Embedding) - 학습 가능한 위치 임베딩 대체
  2. RMSNorm - LayerNorm의 간소화 버전
  3. SwiGLU - GELU FFN의 업그레이드 버전

핵심 직관:
  GPT-2 (2019)와 LLaMA (2023) 사이에 4년의 간극이 있습니다.
  모델 구조는 거의 같지만, 3가지 "부품 교체"가 큰 차이를 만듭니다.

  ┌────────────────────────────────────────────────────────┐
  │           GPT-2 (우리 구현)    →    LLaMA (현대적)      │
  │                                                        │
  │  위치 정보:  학습 가능 임베딩   →   RoPE (회전 인코딩)    │
  │  정규화:    LayerNorm          →   RMSNorm              │
  │  FFN:       GELU + Linear      →   SwiGLU               │
  └────────────────────────────────────────────────────────┘
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# 1. RoPE (Rotary Position Embedding)
# =============================================================================

class RotaryPositionEmbedding(nn.Module):
    """
    RoPE: Rotary Position Embedding.

    기존 방식 (Step 2):
      x = token_emb + position_emb    ← 위치 정보를 "더함"
      문제: position_emb이 별도 파라미터 → block_size 이상으로 일반화 불가

    RoPE 방식:
      Q, K를 위치에 따라 "회전"시킴    ← 위치 정보를 "곱함"

    왜 회전?
      2D 벡터 [x, y]를 각도 theta만큼 회전:
        x' = x·cos(theta) - y·sin(theta)
        y' = x·sin(theta) + y·cos(theta)

      위치 0 → theta = 0 (회전 없음)
      위치 1 → theta = base_angle
      위치 2 → theta = 2 * base_angle
      ...

      Q와 K가 같은 위치에 있으면 → 회전 각도가 같음 → 내적 최대
      Q와 K가 먼 위치에 있으면 → 회전 각도 차이 큼 → 내적 감소

    장점:
      - 학습 파라미터 없음! (수학적으로 계산)
      - block_size를 넘는 길이에도 자연스럽게 일반화
      - 상대적 위치 정보를 자연스럽게 인코딩
    """

    def __init__(self, head_dim, max_seq_len=2048, base=10000.0):
        super().__init__()

        # 주파수 계산: 각 차원 쌍마다 다른 주파수
        # 낮은 차원 → 높은 주파수 (빠르게 회전) → 가까운 위치 구분
        # 높은 차원 → 낮은 주파수 (천천히 회전) → 먼 위치 구분
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, seq_len):
        """
        Args:
            x: 사용하지 않지만 device 참조용
            seq_len: 시퀀스 길이

        Returns:
            cos, sin: (seq_len, head_dim) 형태의 코사인/사인 값
        """
        # 위치 인덱스
        t = torch.arange(seq_len, device=self.inv_freq.device).float()

        # 각 위치 × 각 주파수 → 회전 각도
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, head_dim/2)

        # cos과 sin을 head_dim 크기로 확장 (쌍으로 사용하므로 repeat)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)

        return emb.cos(), emb.sin()


def apply_rope(q, k, cos, sin):
    """
    Q와 K에 RoPE를 적용합니다.

    핵심 연산: 벡터를 2개씩 묶어 2D 회전을 적용

    [q0, q1] → [q0·cos - q1·sin, q0·sin + q1·cos]
    [q2, q3] → [q2·cos - q3·sin, q2·sin + q3·cos]
    ...
    """
    def rotate_half(x):
        """벡터의 앞/뒤 절반을 교환하고 부호 변경"""
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    # (B, n_head, T, head_dim) 형태에 맞게 cos, sin 확장
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_rotated = q * cos + rotate_half(q) * sin
    k_rotated = k * cos + rotate_half(k) * sin

    return q_rotated, k_rotated


# =============================================================================
# 2. RMSNorm (Root Mean Square Layer Normalization)
# =============================================================================

class RMSNorm(nn.Module):
    """
    RMSNorm: LayerNorm의 간소화 버전.

    LayerNorm (Step 5):
      x_norm = (x - mean) / sqrt(var + eps) * gamma + beta
      → 평균을 빼고, 분산으로 나누고, 스케일+시프트

    RMSNorm:
      x_norm = x / sqrt(mean(x^2) + eps) * gamma
      → 평균 빼기 생략! 분산 대신 RMS 사용! beta도 없음!

    왜 더 좋을까?
      - 평균을 빼는 것이 실제로는 큰 의미가 없다는 실험 결과
      - 연산량 감소 (평균 계산 + 빼기 제거)
      - 실전에서 LayerNorm과 비슷하거나 더 좋은 성능
      - LLaMA, Mistral, Gemma 등 대부분의 현대 모델이 사용
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))  # 스케일 파라미터만

    def forward(self, x):
        # RMS (Root Mean Square) 계산
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 정규화 + 스케일
        return x / rms * self.gamma


# =============================================================================
# 3. SwiGLU (Swish-Gated Linear Unit)
# =============================================================================

class SwiGLU(nn.Module):
    """
    SwiGLU: Gated FFN의 업그레이드 버전.

    기존 FFN (Step 5):
      x → Linear(4x) → GELU → Linear(x) → output
      1개의 경로

    SwiGLU:
      x → Linear(4x) → SiLU ─┐
      x → Linear(4x) ────────┤─→ elementwise multiply → Linear(x) → output
      2개의 경로 (게이팅!)

    왜 더 좋을까?
      - Gate 경로가 "어떤 정보를 통과시킬지" 제어 (attention의 gate 역할)
      - Swish(SiLU) 활성화: x * sigmoid(x) → smooth gating
      - PaLM, LLaMA 등에서 일관적으로 성능 향상 확인

    Note: 2개의 업프로젝션 + 1개의 다운프로젝션으로 파라미터가 약간 더 많지만,
    hidden_dim을 2/3로 줄여서 총 파라미터를 비슷하게 맞춤.
    """

    def __init__(self, n_embd, dropout=0.1):
        super().__init__()

        # 2/3 * 4 * n_embd로 조정 (파라미터 수 균형)
        hidden_dim = int(2 / 3 * 4 * n_embd)
        # 8의 배수로 반올림 (GPU 효율성)
        hidden_dim = ((hidden_dim + 7) // 8) * 8

        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)  # gate 경로
        self.w2 = nn.Linear(hidden_dim, n_embd, bias=False)  # 다운프로젝션
        self.w3 = nn.Linear(n_embd, hidden_dim, bias=False)  # value 경로
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Gate: SiLU 활성화를 적용한 경로
        gate = F.silu(self.w1(x))
        # Value: 활성화 없이 선형 변환
        value = self.w3(x)
        # Element-wise 곱 → 게이팅
        x = gate * value
        # 다운프로젝션
        x = self.w2(x)
        return self.dropout(x)


# =============================================================================
# 4. 현대적 Transformer Block (모든 업그레이드 적용)
# =============================================================================

class ModernMultiHeadAttention(nn.Module):
    """RoPE를 사용하는 현대적 Multi-Head Attention"""

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # RoPE (위치 임베딩 대체!)
        self.rope = RotaryPositionEmbedding(self.head_dim, block_size)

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

        # RoPE 적용! (Position Embedding 대신)
        cos, sin = self.rope(x, T)
        Q, K = apply_rope(Q, K, cos, sin)

        attn = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        attn = self.attn_dropout(F.softmax(attn, dim=-1))
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class ModernTransformerBlock(nn.Module):
    """
    현대적 Transformer Block.

    변경점:
      LayerNorm  → RMSNorm
      GELU FFN   → SwiGLU
      Pos Embed  → RoPE (Attention 내부에서 적용)
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)       # LayerNorm → RMSNorm
        self.ln2 = RMSNorm(n_embd)       # LayerNorm → RMSNorm
        self.attn = ModernMultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffn = SwiGLU(n_embd, dropout)  # GELU FFN → SwiGLU

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 10] Modern Upgrades: RoPE + RMSNorm + SwiGLU")
    print("=" * 60)

    n_embd = 64
    n_head = 4
    head_dim = n_embd // n_head
    block_size = 64

    # ---- 1. RoPE Demo ----
    print("\n" + "-" * 50)
    print("1. RoPE (Rotary Position Embedding)")
    print("-" * 50)

    rope = RotaryPositionEmbedding(head_dim, block_size)
    cos, sin = rope(None, 8)

    print(f"\n  head_dim: {head_dim}")
    print(f"  cos shape: {cos.shape}  (seq_len, head_dim)")
    print(f"  sin shape: {sin.shape}")
    print(f"\n  Position 0 cos: {[f'{v:.3f}' for v in cos[0, :4].tolist()]}")
    print(f"  Position 1 cos: {[f'{v:.3f}' for v in cos[1, :4].tolist()]}")
    print(f"  Position 7 cos: {[f'{v:.3f}' for v in cos[7, :4].tolist()]}")

    print(f"""
  Key Insight:
    - No learnable parameters!
    - Position info encoded as rotation angles
    - Nearby positions -> small angle difference -> high dot product
    - Far positions -> large angle difference -> low dot product
    - Generalizes to longer sequences naturally
    """)

    # ---- 2. RMSNorm vs LayerNorm ----
    print("-" * 50)
    print("2. RMSNorm vs LayerNorm")
    print("-" * 50)

    x = torch.randn(2, 10, n_embd)

    ln = nn.LayerNorm(n_embd)
    rmsn = RMSNorm(n_embd)

    ln_out = ln(x)
    rms_out = rmsn(x)

    ln_params = sum(p.numel() for p in ln.parameters())
    rms_params = sum(p.numel() for p in rmsn.parameters())

    print(f"\n  LayerNorm params: {ln_params}  (gamma + beta)")
    print(f"  RMSNorm params:  {rms_params}  (gamma only)")
    print(f"  -> {ln_params - rms_params} fewer parameters")
    print(f"  -> No mean subtraction, no beta -> faster computation")

    # ---- 3. SwiGLU vs GELU FFN ----
    print("\n" + "-" * 50)
    print("3. SwiGLU vs GELU FFN")
    print("-" * 50)

    # Standard FFN
    gelu_ffn = nn.Sequential(
        nn.Linear(n_embd, 4 * n_embd),
        nn.GELU(),
        nn.Linear(4 * n_embd, n_embd),
    )
    gelu_params = sum(p.numel() for p in gelu_ffn.parameters())

    # SwiGLU
    swiglu = SwiGLU(n_embd)
    swiglu_params = sum(p.numel() for p in swiglu.parameters())

    print(f"\n  GELU FFN:  {gelu_params:,} params  (1 path)")
    print(f"  SwiGLU:    {swiglu_params:,} params  (2 paths + gate)")
    print(f"""
  SwiGLU structure:
    x --[Linear]--> SiLU(x) --+
                               |--> multiply --> [Linear] --> output
    x --[Linear]--> x --------+
    """)

    # ---- 4. Full comparison ----
    print("-" * 50)
    print("4. GPT-2 Block vs LLaMA Block")
    print("-" * 50)

    # Our GPT-2 style block (from Step 5)
    class OldBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)
            self.ffn = nn.Sequential(
                nn.Linear(n_embd, 4*n_embd), nn.GELU(),
                nn.Linear(4*n_embd, n_embd))
        def forward(self, x): return x

    # Modern LLaMA style block
    modern = ModernTransformerBlock(n_embd, n_head, block_size)

    old_params = sum(p.numel() for p in OldBlock().parameters())

    x = torch.randn(2, 16, n_embd)
    modern.eval()
    with torch.no_grad():
        out = modern(x)

    print(f"\n  Input:  {x.shape}")
    print(f"  Output: {out.shape}")

    print(f"""
  ┌──────────────┬─────────────────┬──────────────────┐
  |              | GPT-2 (Step 5)  | LLaMA (Step 10)  |
  +──────────────+─────────────────+──────────────────+
  | Pos Embed    | Learned          | RoPE (no params) |
  | Norm         | LayerNorm        | RMSNorm          |
  | FFN          | GELU             | SwiGLU           |
  | Bias         | Yes              | No               |
  +──────────────+─────────────────+──────────────────+

  These 3 changes are what separates a 2019 model from a 2024 model!
  The core idea (Attention + FFN + Residual) remains identical.
""")
