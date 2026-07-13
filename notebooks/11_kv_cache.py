"""
=============================================================================
 Step 11: KV Cache - 추론 속도를 수배 높이는 캐싱 기법
=============================================================================

이 스크립트에서 배우는 것:
  1. Auto-regressive 생성에서 중복 계산이 발생하는 이유
  2. KV Cache의 원리: 이전 토큰의 K, V를 재활용
  3. KV Cache 유무에 따른 속도 비교
  4. 메모리-속도 트레이드오프

핵심 직관:
  텍스트 생성 시, 한 번에 1토큰씩 생성:
    Step 1: "The"         → 전체 Q,K,V 계산
    Step 2: "The cat"     → "The"의 K,V를 다시 계산? 낭비!
    Step 3: "The cat sat" → "The cat"의 K,V를 또 계산? 낭비!

  KV Cache:
    Step 1: "The"         → K1,V1 계산 & 저장
    Step 2: "cat"만 추가  → K2,V2만 새로 계산, K1,V1은 캐시에서!
    Step 3: "sat"만 추가  → K3,V3만 새로 계산, K1,K2,V1,V2는 캐시에서!

  결과: O(T^2) → O(T) per step!
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time


# =============================================================================
# 1. KV Cache 없는 Attention (기존 방식)
# =============================================================================

class AttentionWithoutCache(nn.Module):
    """
    기존 Self-Attention: 매 생성 단계마다 전체 시퀀스를 다시 계산.

    "The cat sat" 생성 시:
      Step 1: Q,K,V for ["The"]           → 1개 토큰 처리
      Step 2: Q,K,V for ["The", "cat"]    → 2개 토큰 전체 재처리!
      Step 3: Q,K,V for ["The", "cat", "sat"] → 3개 토큰 전체 재처리!!

    총 연산: 1 + 2 + 3 + ... + T = T(T+1)/2 ≈ O(T^2)
    """

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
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

        attn = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# =============================================================================
# 2. KV Cache 있는 Attention
# =============================================================================

class AttentionWithKVCache(nn.Module):
    """
    KV Cache 적용 Self-Attention.

    "The cat sat" 생성 시:
      Step 1: Q,K,V for ["The"]    → K1,V1을 캐시에 저장
      Step 2: Q for ["cat"]만 계산 → K2,V2만 새로 계산, 캐시에 추가
              캐시: K=[K1,K2], V=[V1,V2]
      Step 3: Q for ["sat"]만 계산 → K3,V3만 새로 계산, 캐시에 추가
              캐시: K=[K1,K2,K3], V=[V1,V2,V3]

    총 연산: 1 + 1 + 1 + ... = T ≈ O(T)  (각 스텝에서 1개 토큰만!)
    """

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        # KV Cache: 이전 단계의 K, V를 저장
        self.k_cache = None
        self.v_cache = None

    def clear_cache(self):
        """캐시 초기화 (새 문장 생성 시작 시)"""
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, use_cache=False):
        """
        Args:
            x: (B, T, C) - 전체 시퀀스 or 새로운 토큰만
            use_cache: True면 KV Cache 사용

        생성 시 사용 패턴:
          1) 첫 호출: x = 전체 프롬프트, use_cache=True → 캐시 초기화 & 저장
          2) 이후: x = 새 토큰 1개, use_cache=True → 캐시에서 이전 K,V 가져옴
        """
        B, T, C = x.shape

        # 현재 입력에 대한 Q, K, V 계산
        Q_new = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K_new = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V_new = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if use_cache:
            if self.k_cache is not None:
                # 이전 캐시에 새로운 K, V 추가
                K = torch.cat([self.k_cache, K_new], dim=2)  # (B, n_head, T_total, head_dim)
                V = torch.cat([self.v_cache, V_new], dim=2)
            else:
                K = K_new
                V = V_new

            # 캐시 업데이트
            self.k_cache = K.detach()
            self.v_cache = V.detach()
        else:
            K = K_new
            V = V_new

        # Attention 계산 (Q는 새 토큰만, K/V는 전체)
        T_total = K.shape[2]
        attn = Q_new @ K.transpose(-2, -1) / (self.head_dim ** 0.5)

        # Causal mask: 새 토큰이 이전 토큰들을 볼 수 있게
        # 생성 시에는 Q가 1개 토큰이므로 마스킹 불필요 (항상 마지막 위치)
        if T > 1:
            mask = torch.tril(torch.ones(T, T_total, device=x.device))
            # 기존 캐시 부분은 모두 볼 수 있음
            if use_cache and self.k_cache is not None:
                pass  # 이미 causal하게 생성됨
            attn = attn.masked_fill(
                mask.view(1, 1, T, T_total) == 0, float('-inf')
            )

        attn = F.softmax(attn, dim=-1)
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# =============================================================================
# 3. 속도 비교
# =============================================================================

def benchmark_kv_cache():
    """KV Cache 유무에 따른 텍스트 생성 속도를 비교합니다."""

    print("=" * 60)
    print("3. Speed Benchmark: With vs Without KV Cache")
    print("=" * 60)

    n_embd = 64
    n_head = 4
    block_size = 256

    # 같은 가중치를 공유하도록 설정
    attn_no_cache = AttentionWithoutCache(n_embd, n_head, block_size)
    attn_with_cache = AttentionWithKVCache(n_embd, n_head, block_size)

    # 가중치 복사
    attn_with_cache.query.weight.data = attn_no_cache.query.weight.data.clone()
    attn_with_cache.key.weight.data = attn_no_cache.key.weight.data.clone()
    attn_with_cache.value.weight.data = attn_no_cache.value.weight.data.clone()
    attn_with_cache.out_proj.weight.data = attn_no_cache.out_proj.weight.data.clone()

    attn_no_cache.eval()
    attn_with_cache.eval()

    prompt_len = 10
    gen_lengths = [20, 50, 100]

    print(f"\n  Prompt length: {prompt_len} tokens")
    print(f"  {'Gen Length':>12} | {'No Cache':>12} | {'With Cache':>12} | {'Speedup':>8}")
    print(f"  {'-'*52}")

    for gen_len in gen_lengths:
        # --- Without Cache ---
        start = time.perf_counter()
        with torch.no_grad():
            for step in range(gen_len):
                seq_len = prompt_len + step
                x = torch.randn(1, seq_len, n_embd)
                _ = attn_no_cache(x)
        time_no_cache = time.perf_counter() - start

        # --- With Cache ---
        attn_with_cache.clear_cache()
        start = time.perf_counter()
        with torch.no_grad():
            # First: process prompt
            x = torch.randn(1, prompt_len, n_embd)
            _ = attn_with_cache(x, use_cache=True)
            # Then: generate one token at a time
            for step in range(gen_len):
                x = torch.randn(1, 1, n_embd)  # 1 token only!
                _ = attn_with_cache(x, use_cache=True)
        time_with_cache = time.perf_counter() - start

        speedup = time_no_cache / time_with_cache if time_with_cache > 0 else 0
        print(f"  {gen_len:>12} | {time_no_cache*1000:>9.1f} ms | {time_with_cache*1000:>9.1f} ms | {speedup:>7.2f}x")

    print(f"""
  Key Insight:
    - Without cache: recompute ALL K,V at each step -> O(T^2) total
    - With cache: compute only NEW K,V at each step -> O(T) total
    - Longer sequences -> bigger speedup!
    - Trade-off: cache uses extra memory (stores all K,V)
    """)


# =============================================================================
# 4. 메모리 분석
# =============================================================================

def memory_analysis():
    """KV Cache의 메모리 사용량을 분석합니다."""

    print("=" * 60)
    print("4. KV Cache Memory Analysis")
    print("=" * 60)

    configs = [
        ("Our Model (CPU)",     64,   4, 2,   64),
        ("GPT-2 Small",        768,  12, 12,  1024),
        ("LLaMA-7B",          4096,  32, 32,  2048),
        ("LLaMA-70B",         8192,  64, 80,  4096),
    ]

    print(f"\n  {'Model':<20} | {'KV Cache / token':>18} | {'KV Cache (max seq)':>20}")
    print(f"  {'-'*65}")

    for name, d_model, n_head, n_layer, max_seq in configs:
        # KV Cache per token = 2 (K+V) * n_layer * d_model * sizeof(float16)
        bytes_per_token = 2 * n_layer * d_model * 2  # float16 = 2 bytes
        total_bytes = bytes_per_token * max_seq

        if total_bytes < 1024:
            total_str = f"{total_bytes} B"
        elif total_bytes < 1024**2:
            total_str = f"{total_bytes/1024:.1f} KB"
        elif total_bytes < 1024**3:
            total_str = f"{total_bytes/1024**2:.1f} MB"
        else:
            total_str = f"{total_bytes/1024**3:.1f} GB"

        per_token_str = f"{bytes_per_token} B" if bytes_per_token < 1024 else f"{bytes_per_token/1024:.1f} KB"

        print(f"  {name:<20} | {per_token_str:>18} | {total_str:>20}")

    print(f"""
  Trade-off:
    +) Speed: O(T) instead of O(T^2) per generation step
    -) Memory: Need to store K,V for all layers and all past tokens
    -> For large models with long context, KV cache can use GBs of memory!
    -> This is why GQA (Step 12) and quantized KV cache are important
    """)


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 11] KV Cache")
    print("=" * 60)

    # 1. 문제 설명
    print("\n" + "-" * 50)
    print("1. The Redundant Computation Problem")
    print("-" * 50)
    print("""
  Auto-regressive generation (Step 7):
    Step 1: model("The")              -> next = "cat"
    Step 2: model("The cat")          -> next = "sat"
    Step 3: model("The cat sat")      -> next = "on"

  Without KV Cache:
    Step 1: compute Q,K,V for [The]           (1 token)
    Step 2: compute Q,K,V for [The, cat]      (2 tokens - redo "The"!)
    Step 3: compute Q,K,V for [The, cat, sat] (3 tokens - redo both!)
    Total K,V computations: 1 + 2 + 3 = 6

  With KV Cache:
    Step 1: compute Q,K,V for [The], cache K1,V1    (1 token)
    Step 2: compute Q for [cat] only, use cached K,V (1 token!)
    Step 3: compute Q for [sat] only, use cached K,V (1 token!)
    Total K,V computations: 1 + 1 + 1 = 3  (50% reduction!)
    For 100 tokens: 5050 vs 100 -> 50x reduction!
    """)

    # 2. KV Cache 동작 시연
    print("-" * 50)
    print("2. KV Cache Step-by-Step Demo")
    print("-" * 50)

    n_embd = 64
    n_head = 4

    attn = AttentionWithKVCache(n_embd, n_head, block_size=64)
    attn.eval()

    print(f"\n  Simulating generation of 5 tokens:")
    attn.clear_cache()

    # 프롬프트 (3 토큰)
    prompt = torch.randn(1, 3, n_embd)
    with torch.no_grad():
        out = attn(prompt, use_cache=True)
    print(f"    Prompt (3 tokens): cache K shape = {attn.k_cache.shape}")

    # 생성 (1 토큰씩)
    for i in range(5):
        new_token = torch.randn(1, 1, n_embd)
        with torch.no_grad():
            out = attn(new_token, use_cache=True)
        print(f"    Gen token {i+1}: input=1 token, cache K shape = {attn.k_cache.shape}")

    print(f"""
  Observation:
    - Prompt: K cache grows to (1, {n_head}, 3, {n_embd//n_head})
    - Each gen step: cache grows by 1 in sequence dim
    - Only 1 token computed per step (not the full sequence!)
    """)

    # 3. 벤치마크
    benchmark_kv_cache()

    # 4. 메모리 분석
    memory_analysis()

    # 5. 요약
    print(f"""
{'=' * 60}
Summary: KV Cache
{'=' * 60}

  What it does:
    Stores previously computed K and V matrices
    -> Only compute Q for new tokens
    -> Reuse cached K,V from previous steps

  When to use:
    - Text generation (auto-regressive decoding)
    - NOT during training (full sequence available)

  Complexity improvement:
    Without cache: O(T^2) total computations
    With cache:    O(T) total computations

  Memory cost:
    2 * n_layer * d_model * seq_len * sizeof(dtype) per sequence
""")
