"""
=============================================================================
 Step 9: SSM & Mamba - Attention 없이 시퀀스 처리하기
=============================================================================

이 스크립트에서 배우는 것:
  1. State Space Model (SSM)의 핵심 수학
  2. "Attention의 근본적 한계"와 SSM의 해결 방식
  3. Mamba의 핵심 혁신: Selective Scan (입력 의존적 파라미터)
  4. Mamba Block 구현
  5. Attention 기반 모델과의 비교

핵심 직관:
  Self-Attention의 문제:
    - 모든 토큰 쌍을 비교 → O(T^2) 복잡도
    - 시퀀스가 길어지면 메모리와 시간이 폭발적으로 증가
    - 1000 토큰: 1M 비교, 10000 토큰: 100M 비교!

  SSM/Mamba의 해결:
    - "숨겨진 상태(hidden state)"를 통해 시퀀스를 처리
    - 각 토큰을 볼 때 상태를 업데이트 → O(T) 복잡도!
    - RNN처럼 순차적이지만, 병렬 스캔 알고리즘으로 빠르게 계산

바뀌는 부분:
  ┌──────────────────────────────────────────────────────────────┐
  │  기존 Transformer (Step 5):                                  │
  │    LN → [Multi-Head Attention] → (+) → LN → FFN → (+)      │
  │          ^^^^^^^^^^^^^^^^^^^^                                │
  │          O(T^2) - 모든 쌍 비교                                │
  │                                                              │
  │  Mamba (Step 9):                                             │
  │    LN → [Mamba Block] → (+)                                 │
  │          ^^^^^^^^^^^^                                        │
  │          O(T) - 순차적 상태 업데이트                            │
  │                                                              │
  │  → Attention + FFN 전체가 Mamba Block 하나로 대체!            │
  └──────────────────────────────────────────────────────────────┘
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import math


# =============================================================================
# 1. State Space Model (SSM) 기초
# =============================================================================

def demo_ssm_basics():
    """
    State Space Model의 핵심 수학을 단계별로 이해합니다.

    SSM은 연속 시간 시스템을 이산화한 것입니다:

    연속 시간 (미분방정식):
      h'(t) = A·h(t) + B·x(t)     ← 상태 업데이트
      y(t)  = C·h(t) + D·x(t)     ← 출력 계산

    이산 시간 (실제 구현):
      h[t] = A_bar·h[t-1] + B_bar·x[t]    ← 이전 상태 + 현재 입력
      y[t] = C·h[t] + D·x[t]              ← 출력

    여기서:
      h = hidden state (숨겨진 상태, 크기 N)
      x = input (입력, 크기 1)
      y = output (출력, 크기 1)
      A = state matrix (N×N) - 상태가 어떻게 변하는지
      B = input matrix (N×1) - 입력이 상태에 미치는 영향
      C = output matrix (1×N) - 상태에서 출력을 어떻게 뽑는지
      D = skip connection (1×1) - 입력을 출력에 직접 연결

    RNN과의 비교:
      RNN:  h[t] = tanh(W_h·h[t-1] + W_x·x[t])
      SSM:  h[t] = A·h[t-1] + B·x[t]
      → SSM은 선형! (비선형성은 다른 곳에서 추가)
      → 선형이라서 병렬 스캔이 가능!
    """
    print("=" * 60)
    print("1. State Space Model (SSM) Basics")
    print("=" * 60)

    torch.manual_seed(42)

    # --- 간단한 SSM 시연 ---
    N = 4   # 상태 차원 (hidden state size)
    T = 8   # 시퀀스 길이

    # SSM 파라미터 (단순화)
    A = torch.randn(N, N) * 0.5   # 상태 전이 행렬
    B = torch.randn(N, 1)         # 입력 행렬
    C = torch.randn(1, N)         # 출력 행렬
    D = torch.tensor([[0.1]])      # 스킵 연결

    # 입력 시퀀스
    x = torch.randn(T, 1)

    print(f"\n  State dimension (N): {N}")
    print(f"  Sequence length (T): {T}")
    print(f"  A shape: {A.shape} (state transition)")
    print(f"  B shape: {B.shape} (input projection)")
    print(f"  C shape: {C.shape} (output projection)")

    # 순차적 처리 (recurrent mode)
    h = torch.zeros(N, 1)  # 초기 상태
    outputs = []

    print(f"\n  Sequential processing (recurrent mode):")
    print(f"  {'Step':>6} | {'Input':>8} | {'h norm':>8} | {'Output':>8}")
    print(f"  {'-'*42}")

    for t in range(T):
        h = A @ h + B * x[t]    # 상태 업데이트
        y = C @ h + D * x[t]    # 출력 계산
        outputs.append(y.item())
        print(f"  {t:>6} | {x[t].item():>8.3f} | {h.norm().item():>8.3f} | {y.item():>8.3f}")

    print(f"""
  Key Insight:
    - Each step only depends on h[t-1] and x[t]
    - Hidden state h accumulates information from ALL past inputs
    - Complexity: O(T) - linear in sequence length!
    - Compare with Attention: O(T^2) - quadratic!

  For T=1000:  SSM ~1,000 ops  vs  Attention ~1,000,000 ops
  For T=10000: SSM ~10,000 ops vs  Attention ~100,000,000 ops
    """)

    return outputs


# =============================================================================
# 2. Mamba의 핵심 혁신: Selective Scan
# =============================================================================

def demo_selective_scan():
    """
    Mamba의 핵심 혁신: Selective State Space Model.

    기존 SSM의 한계:
      A, B, C가 모든 토큰에 대해 동일 (input-independent)
      → "the"나 "cat"이나 같은 방식으로 상태를 업데이트
      → 중요한 정보와 불필요한 정보를 구분 못함!

    Mamba의 해결:
      B, C, delta(step size)를 입력에 의존적으로 만듦!
      → 각 토큰이 자신의 중요도에 따라 상태 업데이트 방식을 조절

      예: "The cat sat on the mat and then the cat"
        "cat" → delta 크게, B 강하게 → 상태에 강하게 기록!
        "the" → delta 작게, B 약하게 → 상태에 약하게 기록...

    이것이 "Selective" Scan이라 불리는 이유입니다.
    """
    print("=" * 60)
    print("2. Selective Scan (Mamba's Key Innovation)")
    print("=" * 60)

    print("""
  Standard SSM (S4):
    A, B, C are FIXED for all tokens
    h[t] = A_bar * h[t-1] + B_bar * x[t]
    -> Same dynamics regardless of content

  Selective SSM (Mamba):
    B(x), C(x), delta(x) DEPEND ON INPUT
    B_t = Linear(x[t])     <- input-dependent!
    C_t = Linear(x[t])     <- input-dependent!
    delta_t = softplus(Linear(x[t]))  <- input-dependent!
    h[t] = A_bar(delta_t) * h[t-1] + B_bar(delta_t, B_t) * x[t]
    -> Dynamics change based on what the model sees!

  Why "Selective"?
    delta controls HOW MUCH to update the state:
    - Large delta -> "remember this token!" (strong update)
    - Small delta -> "ignore this token" (weak update)

    This is similar to the gate in LSTM/GRU,
    but derived from continuous-time SSM theory!
    """)


# =============================================================================
# 3. Selective SSM 구현
# =============================================================================

class SelectiveSSM(nn.Module):
    """
    Selective State Space Model (Mamba의 핵심 컴포넌트).

    기존 Self-Attention을 완전히 대체합니다.
    O(T^2) → O(T) 복잡도 달성.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        """
        Args:
            d_model: 입력 차원 (= n_embd)
            d_state: SSM 상태 차원 (N) - 클수록 더 많은 정보 저장
            d_conv: 로컬 컨볼루션 커널 크기
            expand: 내부 확장 비율
        """
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand  # 내부 차원

        # 입력 프로젝션: d_model → 2 * d_inner (x와 z 두 경로)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # 1D 컨볼루션: 로컬 문맥 포착 (Attention 없이도 인접 토큰 정보 활용)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner  # depthwise convolution
        )

        # === Selective 파라미터 (입력 의존적!) ===
        # B를 입력에서 생성
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        # C를 입력에서 생성
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)
        # delta (step size)를 입력에서 생성
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        # A 파라미터: 상태 전이 (로그 공간에서 초기화)
        # 로그 공간 초기화: 안정적인 학습을 위해
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # D 파라미터: 스킵 연결
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 출력 프로젝션: d_inner → d_model
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, T, d_model) 입력

        Returns:
            output: (B, T, d_model) 출력
        """
        B, T, D = x.shape

        # 1. 입력 프로젝션 → 두 경로로 분리
        xz = self.in_proj(x)  # (B, T, 2*d_inner)
        x_path, z = xz.chunk(2, dim=-1)  # 각각 (B, T, d_inner)

        # 2. 1D 컨볼루션 (로컬 문맥)
        x_conv = x_path.transpose(1, 2)  # (B, d_inner, T)
        x_conv = self.conv1d(x_conv)[:, :, :T]  # padding 제거
        x_conv = x_conv.transpose(1, 2)  # (B, T, d_inner)
        x_conv = F.silu(x_conv)  # SiLU 활성화

        # 3. Selective SSM 파라미터 생성 (입력 의존적!)
        B_t = self.B_proj(x_conv)   # (B, T, d_state)
        C_t = self.C_proj(x_conv)   # (B, T, d_state)

        # delta: step size (softplus로 양수 보장)
        dt = F.softplus(self.dt_proj(x_conv))  # (B, T, d_inner)

        # A: 상태 전이 행렬 (로그 공간에서 복원)
        A = -torch.exp(self.A_log)  # (d_inner, d_state) - 음수로 안정성 보장

        # 4. Selective Scan (순차적 상태 업데이트)
        y = self._selective_scan(x_conv, dt, A, B_t, C_t)  # (B, T, d_inner)

        # 5. Skip connection (D)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x_conv

        # 6. Gate와 곱하기 (z 경로)
        y = y * F.silu(z)

        # 7. 출력 프로젝션
        output = self.out_proj(y)  # (B, T, d_model)

        return output

    def _selective_scan(self, x, dt, A, B, C):
        """
        Selective Scan: SSM의 순차적 상태 업데이트.

        각 시간 단계에서:
          h[t] = A_bar * h[t-1] + B_bar * x[t]
          y[t] = C[t] @ h[t]

        여기서 A_bar, B_bar는 이산화된 버전:
          A_bar = exp(delta * A)    ← ZOH (Zero-Order Hold) 이산화
          B_bar = delta * B         ← 간소화된 이산화

        Args:
            x: (B, T, d_inner) 입력
            dt: (B, T, d_inner) step sizes
            A: (d_inner, d_state) 상태 전이
            B: (B, T, d_state) 입력 의존적 B
            C: (B, T, d_state) 입력 의존적 C
        """
        batch_size, T, d_inner = x.shape
        d_state = A.shape[1]

        # 출력 저장
        outputs = []

        # 초기 hidden state
        h = torch.zeros(batch_size, d_inner, d_state, device=x.device)

        for t in range(T):
            # 현재 시간 단계의 파라미터
            dt_t = dt[:, t, :]          # (B, d_inner)
            B_t = B[:, t, :]            # (B, d_state)
            C_t = C[:, t, :]            # (B, d_state)
            x_t = x[:, t, :]            # (B, d_inner)

            # 이산화: A_bar = exp(delta * A)
            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))  # (B, d_inner, d_state)

            # 이산화: B_bar = delta * B
            dB = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)  # (B, d_inner, d_state)

            # 상태 업데이트: h = A_bar * h + B_bar * x
            h = dA * h + dB * x_t.unsqueeze(-1)  # (B, d_inner, d_state)

            # 출력: y = C @ h (내적)
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1)  # (B, d_inner)
            outputs.append(y_t)

        return torch.stack(outputs, dim=1)  # (B, T, d_inner)


# =============================================================================
# 4. Mamba Block
# =============================================================================

class MambaBlock(nn.Module):
    """
    Mamba Block: Attention + FFN 전체를 대체하는 블록.

    기존 Transformer에서:
      LN → MHA → (+) → LN → FFN → (+)    [2개의 서브블록]

    Mamba에서:
      LN → Selective SSM → (+)             [1개의 서브블록!]

    Mamba Block이 Attention과 FFN을 모두 대체하는 이유:
    - 내부 확장(expand=2)이 FFN의 역할을 함
    - SiLU 게이팅이 비선형 변환을 함
    - Conv1d가 로컬 패턴을 포착
    - Selective SSM이 장거리 의존성을 포착
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-Norm + SSM + Residual
        residual = x
        x = self.norm(x)
        x = self.ssm(x)
        x = self.dropout(x)
        return residual + x


# =============================================================================
# 5. Mamba 언어 모델
# =============================================================================

@dataclass
class MambaConfig:
    """Mamba 모델 설정"""
    vocab_size: int = 50257
    block_size: int = 64
    d_model: int = 64          # 모델 차원 (= n_embd)
    n_layer: int = 2           # Mamba 블록 수
    d_state: int = 16          # SSM 상태 차원
    d_conv: int = 4            # 컨볼루션 커널 크기
    expand: int = 2            # 내부 확장 비율
    dropout: float = 0.1


class MambaLM(nn.Module):
    """
    Mamba 기반 언어 모델.

    GPTModel (Step 6)과의 차이:
    - TransformerBlock → MambaBlock
    - Attention 완전 제거!
    - Positional Embedding 불필요 (SSM이 순서 정보를 내재적으로 처리)
    - 나머지 (Token Embedding, LM Head, Weight Tying)는 동일
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Token Embedding (동일)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # Position Embedding: Mamba에서는 선택적!
        # SSM은 순차 처리 특성상 위치 정보를 내재적으로 가짐
        # 하지만 추가하면 성능이 소폭 향상될 수 있음
        self.emb_dropout = nn.Dropout(config.dropout)

        # Mamba Blocks (Attention 대신!)
        self.blocks = nn.ModuleList([
            MambaBlock(
                config.d_model,
                config.d_state,
                config.d_conv,
                config.expand,
                config.dropout,
            )
            for _ in range(config.n_layer)
        ])

        # 출력 (동일)
        self.ln_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, targets=None):
        B, T = token_ids.shape

        # Embedding (위치 임베딩 없음!)
        x = self.token_embedding(token_ids)  # (B, T, d_model)
        x = self.emb_dropout(x)

        # Mamba Blocks
        for block in self.blocks:
            x = block(x)

        # 출력
        x = self.ln_final(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.block_size:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_ids = torch.cat([token_ids, next_token], dim=1)
        return token_ids


# =============================================================================
# 6. Complexity comparison
# =============================================================================

def complexity_comparison():
    """Attention vs SSM 복잡도를 실제로 비교합니다."""

    print("=" * 60)
    print("5. Complexity: Attention O(T^2) vs SSM O(T)")
    print("=" * 60)

    import time

    d_model = 64

    # Simple attention
    class SimpleAttention(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.qkv = nn.Linear(d, 3*d, bias=False)
        def forward(self, x):
            B, T, C = x.shape
            qkv = self.qkv(x).chunk(3, dim=-1)
            q, k, v = qkv
            attn = (q @ k.transpose(-2,-1)) / math.sqrt(C)
            mask = torch.tril(torch.ones(T, T, device=x.device))
            attn = attn.masked_fill(mask == 0, float('-inf'))
            attn = F.softmax(attn, dim=-1)
            return attn @ v

    attn_module = SimpleAttention(d_model)
    ssm_module = SelectiveSSM(d_model, d_state=16, d_conv=4, expand=2)

    attn_module.eval()
    ssm_module.eval()

    print(f"\n  {'Seq Length':>12} | {'Attention':>12} | {'Mamba SSM':>12} | {'Speedup':>8}")
    print(f"  {'-'*52}")

    for T in [32, 64, 128, 256, 512]:
        x = torch.randn(1, T, d_model)

        # Attention timing
        with torch.no_grad():
            start = time.perf_counter()
            for _ in range(10):
                _ = attn_module(x)
            attn_time = (time.perf_counter() - start) / 10

        # SSM timing
        with torch.no_grad():
            start = time.perf_counter()
            for _ in range(10):
                _ = ssm_module(x)
            ssm_time = (time.perf_counter() - start) / 10

        speedup = attn_time / ssm_time if ssm_time > 0 else float('inf')
        print(f"  {T:>12} | {attn_time*1000:>9.2f} ms | {ssm_time*1000:>9.2f} ms | {speedup:>7.2f}x")

    print(f"""
  Note: This is a naive Python implementation of Selective Scan.
  Real Mamba uses CUDA-optimized parallel scan → much faster!
  The O(T) vs O(T^2) advantage becomes dramatic at longer sequences.
    """)


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 9] SSM & Mamba")
    print("=" * 60)

    # 1. SSM 기초
    demo_ssm_basics()

    # 2. Selective Scan 설명
    demo_selective_scan()

    # 3. Mamba Block 테스트
    print("=" * 60)
    print("3. Mamba Block Test")
    print("=" * 60)

    d_model = 64
    block = MambaBlock(d_model, d_state=16, d_conv=4, expand=2)

    x = torch.randn(2, 32, d_model)
    block.eval()
    with torch.no_grad():
        out = block(x)

    block_params = sum(p.numel() for p in block.parameters())
    print(f"\n  Mamba Block:")
    print(f"    Input:  {x.shape}")
    print(f"    Output: {out.shape}")
    print(f"    Params: {block_params:,}")

    # 4. Full Mamba LM
    print("\n" + "=" * 60)
    print("4. Mamba Language Model vs GPT")
    print("=" * 60)

    mamba_config = MambaConfig()
    mamba_model = MambaLM(mamba_config)
    mamba_params = sum(p.numel() for p in mamba_model.parameters())

    # GPT for comparison (same d_model, n_layer)
    # Rough GPT param count
    gpt_emb = 50257 * 64 + 64 * 64  # token + pos embedding
    gpt_attn = 4 * 64 * 64  # Q, K, V, O
    gpt_ffn = 2 * 64 * 256 + 64 + 256  # two linear + biases
    gpt_ln = 2 * 2 * 64  # 2 LN per layer
    gpt_block = (gpt_attn + gpt_ffn + gpt_ln) * 2  # 2 layers
    gpt_total = gpt_emb + gpt_block + 2 * 64  # + final LN

    print(f"""
  Mamba LM:
    d_model: {mamba_config.d_model}
    n_layer: {mamba_config.n_layer}
    d_state: {mamba_config.d_state}
    Parameters: {mamba_params:,}
    Position Embedding: NOT needed!
    Attention: NONE!
    Complexity: O(T) per layer
    """)

    # Forward pass
    input_ids = torch.randint(0, mamba_config.vocab_size, (2, 32))
    targets = torch.randint(0, mamba_config.vocab_size, (2, 32))

    mamba_model.eval()
    with torch.no_grad():
        logits, loss = mamba_model(input_ids, targets)

    print(f"  Forward pass:")
    print(f"    Input:  {input_ids.shape}")
    print(f"    Output: {logits.shape}")
    print(f"    Loss:   {loss.item():.4f}")

    # 5. Complexity comparison
    complexity_comparison()

    # 6. Summary
    print(f"""
{'=' * 60}
Summary: What SSM/Mamba Changes
{'=' * 60}

  Architecture Changes:
  ┌───────────────────────────────────────────────────────────┐
  │  Transformer (Step 5):                                    │
  │    LN -> [Attention O(T^2)] -> (+) -> LN -> [FFN] -> (+) │
  │                                                           │
  │  Mamba (Step 9):                                          │
  │    LN -> [Selective SSM O(T)] -> (+)                      │
  │           ^^^^^^^^^^^^^^^^^^                              │
  │    Replaces BOTH Attention AND FFN!                       │
  └───────────────────────────────────────────────────────────┘

  What is completely removed:
    - Q, K, V matrices (no more quadratic attention!)
    - Causal mask (SSM is naturally causal - processes left to right)
    - Position embedding (SSM has inherent sequence awareness)

  What is new:
    - A, B, C, D matrices (state space parameters)
    - Selective parameters: B(x), C(x), delta(x) depend on input
    - 1D convolution for local context
    - SiLU gating for non-linearity
    - Sequential scan (parallelizable with associative scan)

  What stays the same:
    - Token embedding
    - LayerNorm + Residual connections
    - LM Head + Weight Tying
    - Auto-regressive generation
    - Next token prediction training

  Comparison Table:
  ┌──────────────┬──────────────────┬──────────────────┐
  │              │ Transformer      │ Mamba            │
  ├──────────────┼──────────────────┼──────────────────┤
  │ Complexity   │ O(T^2)           │ O(T)             │
  │ Mechanism    │ Attention        │ Selective SSM    │
  │ Long seq     │ Expensive        │ Efficient        │
  │ Parallelism  │ Full parallel    │ Scan parallel    │
  │ Pos Embed    │ Required         │ Optional         │
  │ Causal Mask  │ Required         │ Built-in         │
  └──────────────┴──────────────────┴──────────────────┘

  Real-world models:
    - Mamba (Gu & Dao, 2023): Original selective SSM
    - Mamba-2: Simplified with SSD (State Space Duality)
    - Jamba (AI21): Hybrid Mamba + Attention
    - Zamba (Zyphra): Mamba backbone + shared attention
""")
