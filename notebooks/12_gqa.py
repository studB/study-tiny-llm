"""
=============================================================================
 Step 12: GQA (Grouped Query Attention) - KV Cache 메모리 절약
=============================================================================

이 스크립트에서 배우는 것:
  1. MHA → MQA → GQA 진화 과정
  2. KV Head를 줄여서 메모리를 절약하는 원리
  3. GQA 구현 및 MHA와의 비교

핵심 직관:
  Step 11에서 배운 KV Cache는 메모리를 많이 씁니다.
  KV Cache 크기 = 2 × n_layer × n_head × head_dim × seq_len

  GQA의 아이디어:
    "Q는 head를 많이 쓰되, K와 V는 head를 적게 쓰자!"
    → KV Cache 크기가 n_kv_head / n_head 비율로 줄어듦!

  ┌───────────────────────────────────────────────────────────┐
  │ MHA  (Step 4): Q=4 heads, K=4 heads, V=4 heads          │
  │   Q1→K1,V1  Q2→K2,V2  Q3→K3,V3  Q4→K4,V4              │
  │   각 Q가 자기만의 K,V 사용  → KV Cache 100%             │
  │                                                          │
  │ GQA (Step 12): Q=4 heads, K=2 groups, V=2 groups        │
  │   Q1,Q2→K1,V1    Q3,Q4→K2,V2                           │
  │   2개의 Q가 K,V를 공유!  → KV Cache 50%                 │
  │                                                          │
  │ MQA: Q=4 heads, K=1 head, V=1 head                      │
  │   Q1,Q2,Q3,Q4 → K1,V1                                  │
  │   모든 Q가 K,V 공유!    → KV Cache 25%                   │
  └───────────────────────────────────────────────────────────┘
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. MHA (Multi-Head Attention) - 기존 방식 (비교용)
# =============================================================================

class MHA(nn.Module):
    """Standard Multi-Head Attention (Step 4 복습)"""

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)     # n_head개의 K
        self.value = nn.Linear(n_embd, n_embd, bias=False)   # n_head개의 V
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1,1,block_size,block_size))

    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        attn = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# =============================================================================
# 2. GQA (Grouped Query Attention)
# =============================================================================

class GQA(nn.Module):
    """
    Grouped Query Attention.

    Q heads = n_head (예: 8)
    KV heads = n_kv_head (예: 2)
    그룹 크기 = n_head / n_kv_head (예: 4)

    → 4개의 Q head가 1개의 KV head를 공유
    → K, V 파라미터와 KV Cache 크기가 n_kv_head/n_head로 감소!

    실제 사용 예:
      LLaMA-2 70B:  n_head=64, n_kv_head=8  → 8배 KV Cache 절약
      Mistral 7B:   n_head=32, n_kv_head=8  → 4배 KV Cache 절약
    """

    def __init__(self, n_embd, n_head, n_kv_head, block_size, dropout=0.1):
        """
        Args:
            n_embd: 임베딩 차원
            n_head: Q head 수 (많음)
            n_kv_head: KV head 수 (적음!)
            block_size: 최대 시퀀스 길이
        """
        super().__init__()

        assert n_head % n_kv_head == 0, \
            f"n_head({n_head})는 n_kv_head({n_kv_head})로 나누어 떨어져야 합니다"

        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_groups = n_head // n_kv_head  # 그룹당 Q head 수
        self.head_dim = n_embd // n_head

        # Q: n_head개의 head (전체)
        self.query = nn.Linear(n_embd, n_head * self.head_dim, bias=False)

        # K, V: n_kv_head개의 head만! (절약!)
        self.key = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.value = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)

        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
                 .view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        """
        핵심: K, V를 repeat하여 Q head 수에 맞춤

        예 (n_head=4, n_kv_head=2):
          Q: [Q1, Q2, Q3, Q4]     → 4개 head
          K: [K1, K2]             → 2개 head
          K expanded: [K1, K1, K2, K2]  → repeat!
          → Q1,Q2는 K1을, Q3,Q4는 K2를 사용
        """
        B, T, C = x.shape

        # Q: (B, T, n_head * head_dim) → (B, n_head, T, head_dim)
        Q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # K, V: (B, T, n_kv_head * head_dim) → (B, n_kv_head, T, head_dim)
        K = self.key(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # KV head를 Q head 수에 맞게 반복 (핵심!)
        # (B, n_kv_head, T, head_dim) → (B, n_head, T, head_dim)
        K = K.repeat_interleave(self.n_groups, dim=1)
        V = V.repeat_interleave(self.n_groups, dim=1)

        # 이후는 MHA와 동일!
        attn = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        attn = self.attn_dropout(F.softmax(attn, dim=-1))
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(out)


# =============================================================================
# 3. MQA (Multi-Query Attention) - GQA의 극단적 케이스
# =============================================================================

class MQA(nn.Module):
    """
    Multi-Query Attention: GQA에서 n_kv_head=1인 특수 케이스.

    모든 Q head가 단 1개의 K, V를 공유!
    → KV Cache가 1/n_head로 최소화
    → 속도 최대, 품질 약간 하락
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        # GQA with n_kv_head=1
        self.gqa = GQA(n_embd, n_head, n_kv_head=1, block_size=block_size, dropout=dropout)

    def forward(self, x):
        return self.gqa(x)


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 12] Grouped Query Attention (GQA)")
    print("=" * 60)

    n_embd = 64
    n_head = 8
    block_size = 64

    # ---- 1. MHA vs GQA vs MQA 비교 ----
    print("\n" + "-" * 50)
    print("1. MHA vs GQA vs MQA: Parameter & KV Cache Comparison")
    print("-" * 50)

    mha = MHA(n_embd, n_head, block_size)
    gqa_4 = GQA(n_embd, n_head, n_kv_head=4, block_size=block_size)
    gqa_2 = GQA(n_embd, n_head, n_kv_head=2, block_size=block_size)
    mqa = MQA(n_embd, n_head, block_size)

    x = torch.randn(2, 16, n_embd)

    configs = [
        ("MHA  (n_kv=8)", mha, n_head),
        ("GQA  (n_kv=4)", gqa_4, 4),
        ("GQA  (n_kv=2)", gqa_2, 2),
        ("MQA  (n_kv=1)", mqa, 1),
    ]

    head_dim = n_embd // n_head
    seq_len = 1024  # 예시 시퀀스 길이

    print(f"\n  n_embd={n_embd}, n_head={n_head}, head_dim={head_dim}")
    print(f"\n  {'Type':<16} | {'KV Params':>10} | {'KV Cache (T={seq_len})':>20} | {'Savings':>8}")
    print(f"  {'-'*62}")

    for name, model, n_kv in configs:
        # KV 파라미터 수
        kv_params = 2 * n_kv * head_dim * n_embd  # K + V linear layers
        # KV Cache 크기 (float16, 1 layer)
        kv_cache_bytes = 2 * n_kv * head_dim * seq_len * 2  # 2=K+V, 2=float16

        savings = f"{n_head / n_kv:.0f}x" if n_kv < n_head else "-"
        cache_str = f"{kv_cache_bytes/1024:.1f} KB"

        print(f"  {name:<16} | {kv_params:>10,} | {cache_str:>20} | {savings:>8}")

    # ---- 2. Forward pass 검증 ----
    print(f"\n" + "-" * 50)
    print("2. Forward Pass Verification")
    print("-" * 50)

    for name, model, _ in configs:
        model.eval()
        with torch.no_grad():
            out = model(x)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  {name}: input={x.shape} -> output={out.shape}, params={total_params:,}")

    # ---- 3. 실제 모델에서의 사용 ----
    print(f"\n" + "-" * 50)
    print("3. GQA in Real Models")
    print("-" * 50)

    real_models = [
        ("GPT-2",       12, 12, "MHA",  768),
        ("LLaMA-1 7B",  32, 32, "MHA",  4096),
        ("LLaMA-2 7B",  32, 32, "MHA",  4096),
        ("LLaMA-2 70B", 64,  8, "GQA",  8192),
        ("LLaMA-3 8B",  32,  8, "GQA",  4096),
        ("Mistral 7B",  32,  8, "GQA",  4096),
        ("Gemma 7B",    16, 16, "MHA",  3072),
    ]

    print(f"\n  {'Model':<16} | {'Q Heads':>8} | {'KV Heads':>9} | {'Type':>5} | {'KV Savings':>11}")
    print(f"  {'-'*58}")

    for name, q_h, kv_h, attn_type, d_model in real_models:
        savings = f"{q_h//kv_h}x" if kv_h < q_h else "-"
        print(f"  {name:<16} | {q_h:>8} | {kv_h:>9} | {attn_type:>5} | {savings:>11}")

    # ---- 4. Summary ----
    print(f"""
{'=' * 60}
Summary: Grouped Query Attention
{'=' * 60}

  Evolution:
    MHA -> GQA -> MQA
    (all KV)  (grouped KV)  (single KV)

  What changes:
    - K and V projections: n_embd -> n_kv_head * head_dim (smaller!)
    - K, V are repeated to match Q heads during attention
    - Everything else is identical

  Benefits:
    - KV Cache memory reduced by n_head / n_kv_head
    - Faster inference (less memory bandwidth)
    - Minimal quality loss (especially with GQA vs MQA)

  When to use:
    - Inference-heavy workloads (serving)
    - Long context models (KV cache is the bottleneck)
    - Large models (LLaMA-2 70B: 8x KV savings!)
""")
