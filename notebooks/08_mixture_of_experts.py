"""
=============================================================================
 Step 8: Mixture of Experts (MoE) - FFN을 여러 전문가로 교체하기
=============================================================================

이 스크립트에서 배우는 것:
  1. MoE의 핵심 아이디어: "모든 토큰에 같은 FFN을 쓸 필요가 있을까?"
  2. Router (게이팅 네트워크): 각 토큰을 어떤 Expert에게 보낼지 결정
  3. Expert FFN: 여러 개의 전문화된 FFN
  4. Top-k 게이팅: 일부 Expert만 활성화 (효율성!)
  5. Load Balancing Loss: Expert가 골고루 사용되도록 유도

핵심 직관:
  기존 Transformer:
    모든 토큰 → 동일한 FFN 하나

  MoE Transformer:
    토큰 "The cat" → Expert 1 (문법 전문가)
    토큰 "sat"     → Expert 3 (동사 전문가)
    토큰 "on mat"  → Expert 2 (장소 전문가)

  → 모델 용량은 늘리면서, 실제 연산량은 비슷하게 유지!
  → Mixtral, Switch Transformer, GShard 등이 이 방식 사용

바뀌는 부분:
  ┌──────────────────────────────────────────────────────────────┐
  │  기존 (Step 5):                                              │
  │    LN → Multi-Head Attention → (+) → LN → [FFN] → (+)      │
  │                                            ▲▲▲              │
  │  MoE (Step 8):                             |||              │
  │    LN → Multi-Head Attention → (+) → LN → [MoE Layer] → (+)│
  │                                             │               │
  │                                    ┌────────┼────────┐      │
  │                                    │        │        │      │
  │                                 Expert1  Expert2  Expert3   │
  │                                  (FFN)   (FFN)    (FFN)     │
  └──────────────────────────────────────────────────────────────┘

  → Attention은 그대로! FFN만 MoE로 교체!
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# =============================================================================
# 1. MoE 설정
# =============================================================================

@dataclass
class MoEConfig:
    """MoE 모델 설정"""
    vocab_size: int = 50257
    block_size: int = 64
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    dropout: float = 0.1

    # === MoE 전용 설정 ===
    num_experts: int = 4      # Expert(전문가) 수
    top_k: int = 2            # 각 토큰이 사용할 Expert 수
    expert_capacity: float = 1.25  # Load balancing용 용량 계수


# =============================================================================
# 2. Router (게이팅 네트워크)
# =============================================================================

class Router(nn.Module):
    """
    Router: 각 토큰을 어떤 Expert에게 보낼지 결정하는 네트워크.

    입력 토큰의 임베딩을 보고, 각 Expert에 대한 "적합도 점수"를 계산합니다.
    그중 Top-k개의 Expert만 선택하여 활성화합니다.

    왜 Top-k?
    - 모든 Expert를 활성화하면 → 그냥 큰 FFN과 같음 (이점 없음)
    - Top-k만 활성화하면 → 연산량은 k/num_experts로 줄어듦!

    예시 (num_experts=4, top_k=2):
      토큰 "cat" → 점수: [0.1, 0.7, 0.05, 0.15]
                → Top-2 선택: Expert 1 (0.7), Expert 3 (0.15)
                → 나머지는 비활성화 (연산 안 함!)
    """

    def __init__(self, n_embd, num_experts, top_k):
        super().__init__()

        self.top_k = top_k
        self.num_experts = num_experts

        # 게이팅 네트워크: 입력 → 각 Expert에 대한 점수
        self.gate = nn.Linear(n_embd, num_experts, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, T, n_embd) 입력 텐서

        Returns:
            router_weights: (B, T, top_k) 선택된 Expert들의 가중치 (softmax 후)
            expert_indices: (B, T, top_k) 선택된 Expert들의 인덱스
            router_logits: (B, T, num_experts) 전체 Expert에 대한 로짓 (loss 계산용)
        """
        # 각 Expert에 대한 점수 계산
        router_logits = self.gate(x)  # (B, T, num_experts)

        # Top-k Expert 선택
        top_k_logits, expert_indices = torch.topk(
            router_logits, self.top_k, dim=-1
        )  # 둘 다 (B, T, top_k)

        # 선택된 Expert들에 대해 softmax → 가중치
        # 선택된 것들 사이에서만 확률 분포를 만듦
        router_weights = F.softmax(top_k_logits, dim=-1)  # (B, T, top_k)

        return router_weights, expert_indices, router_logits


# =============================================================================
# 3. Expert (전문가 FFN)
# =============================================================================

class Expert(nn.Module):
    """
    하나의 Expert = 하나의 FFN.

    기존 Step 5의 FeedForward와 구조는 동일합니다.
    차이점은 여러 개가 존재하고, Router가 선택한 토큰만 처리한다는 것!
    """

    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# 4. MoE Layer (Router + Experts 결합)
# =============================================================================

class MoELayer(nn.Module):
    """
    Mixture of Experts Layer.

    기존 FFN 자리에 들어가는 레이어입니다.

    동작 과정:
      1. Router가 각 토큰에 대해 Top-k Expert를 선택
      2. 선택된 Expert들만 해당 토큰을 처리
      3. 각 Expert의 출력을 Router 가중치로 가중합
      4. Load Balancing Loss 계산 (보조 손실)

    Load Balancing Loss가 필요한 이유:
      Router가 특정 Expert만 계속 선택하면?
      → 일부 Expert만 학습되고, 나머지는 낭비
      → "Expert 붕괴" (Expert Collapse) 현상
      → 보조 손실로 Expert가 골고루 사용되도록 유도!
    """

    def __init__(self, config):
        super().__init__()

        self.num_experts = config.num_experts
        self.top_k = config.top_k

        # Router
        self.router = Router(config.n_embd, config.num_experts, config.top_k)

        # Expert들 (nn.ModuleList로 관리)
        self.experts = nn.ModuleList([
            Expert(config.n_embd, config.dropout)
            for _ in range(config.num_experts)
        ])

    def forward(self, x):
        """
        Args:
            x: (B, T, n_embd)

        Returns:
            output: (B, T, n_embd) MoE 출력
            aux_loss: Load Balancing 보조 손실
        """
        B, T, C = x.shape

        # 1. Router로 Expert 선택
        router_weights, expert_indices, router_logits = self.router(x)
        # router_weights: (B, T, top_k) - 선택된 Expert 가중치
        # expert_indices: (B, T, top_k) - 선택된 Expert 인덱스

        # 2. 각 Expert의 출력을 가중합
        output = torch.zeros_like(x)  # (B, T, C)

        # 간단한 구현: 각 Expert를 순회하며 해당 토큰들만 처리
        # (실제 프로덕션에서는 배치 처리로 최적화)
        for k in range(self.top_k):
            for expert_idx in range(self.num_experts):
                # 이 Expert가 선택된 위치 찾기
                mask = (expert_indices[:, :, k] == expert_idx)  # (B, T)

                if mask.any():
                    # 선택된 토큰들만 Expert에 통과
                    expert_input = x[mask]  # (num_selected, C)
                    expert_output = self.experts[expert_idx](expert_input)

                    # 가중치를 곱해서 더하기
                    weights = router_weights[:, :, k][mask].unsqueeze(-1)  # (num_selected, 1)
                    output[mask] += weights * expert_output

        # 3. Load Balancing Loss 계산
        aux_loss = self._load_balancing_loss(router_logits)

        return output, aux_loss

    def _load_balancing_loss(self, router_logits):
        """
        Load Balancing 보조 손실.

        각 Expert가 처리하는 토큰 수가 균등해지도록 유도합니다.

        수식: aux_loss = num_experts * sum(f_i * p_i)
          f_i = Expert i에 라우팅된 토큰 비율
          p_i = Expert i에 대한 평균 라우팅 확률
        """
        # 각 Expert에 대한 라우팅 확률
        routing_probs = F.softmax(router_logits, dim=-1)  # (B, T, num_experts)

        # 각 Expert에 대한 평균 확률
        mean_probs = routing_probs.mean(dim=[0, 1])  # (num_experts,)

        # 각 Expert가 Top-1으로 선택된 비율
        expert_indices = torch.argmax(router_logits, dim=-1)  # (B, T)
        freq = torch.zeros(self.num_experts, device=router_logits.device)
        for i in range(self.num_experts):
            freq[i] = (expert_indices == i).float().mean()

        # 균등하면 f_i * p_i가 모두 1/N² → sum = 1/N
        # 불균등하면 이 값이 커짐 → 패널티!
        aux_loss = self.num_experts * (freq * mean_probs).sum()

        return aux_loss


# =============================================================================
# 5. MoE Transformer Block (기존 Block과 비교)
# =============================================================================

class MultiHeadAttention(nn.Module):
    """Multi-Head Attention (Step 4와 동일 - 변경 없음!)"""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        attn = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        attn = self.attn_dropout(F.softmax(attn, dim=-1))
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class MoETransformerBlock(nn.Module):
    """
    MoE Transformer Block.

    기존 TransformerBlock과의 차이:
      기존: LN → MHA → (+) → LN → [FFN]       → (+)
      MoE:  LN → MHA → (+) → LN → [MoE Layer] → (+)
                                     ▲▲▲▲▲▲▲▲
                                     여기만 다름!

    Attention은 완전히 동일합니다.
    FFN 자리에 MoE Layer (Router + 여러 Expert)가 들어갑니다.
    """

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

        # Attention은 기존과 동일!
        self.attn = MultiHeadAttention(config)

        # FFN 대신 MoE Layer!
        self.moe = MoELayer(config)

    def forward(self, x):
        # Sub-block 1: Attention (변경 없음)
        x = x + self.attn(self.ln1(x))

        # Sub-block 2: MoE (FFN 대신!)
        moe_out, aux_loss = self.moe(self.ln2(x))
        x = x + moe_out

        return x, aux_loss


# =============================================================================
# 6. MoE GPT 모델
# =============================================================================

class MoEGPTModel(nn.Module):
    """
    MoE를 적용한 GPT 모델.

    기존 GPTModel (Step 6)과의 차이:
    - TransformerBlock → MoETransformerBlock
    - Loss에 Load Balancing 보조 손실 추가
    - 나머지는 모두 동일!
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Embedding (동일)
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.emb_dropout = nn.Dropout(config.dropout)

        # MoE Transformer Blocks (변경!)
        self.blocks = nn.ModuleList([
            MoETransformerBlock(config) for _ in range(config.n_layer)
        ])

        # 출력 (동일)
        self.ln_final = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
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

        tok_emb = self.token_embedding(token_ids)
        pos_emb = self.position_embedding(torch.arange(T, device=token_ids.device))
        x = self.emb_dropout(tok_emb + pos_emb)

        # 모든 블록의 보조 손실 누적
        total_aux_loss = 0.0
        for block in self.blocks:
            x, aux_loss = block(x)
            total_aux_loss += aux_loss

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # 주 손실 (Next Token Prediction)
            main_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
            # 총 손실 = 주 손실 + 0.01 × 보조 손실
            # 0.01은 보조 손실의 비중 (너무 크면 주 학습을 방해)
            loss = main_loss + 0.01 * total_aux_loss

        return logits, loss


# =============================================================================
# 메인: MoE 개념 시연
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 8] Mixture of Experts (MoE)")
    print("=" * 60)

    config = MoEConfig()

    # ---- 1. Router 동작 시연 ----
    print("\n" + "-" * 50)
    print("1. Router (Expert Routing)")
    print("-" * 50)

    router = Router(config.n_embd, config.num_experts, config.top_k)
    x = torch.randn(1, 6, config.n_embd)  # 6개 토큰

    router.eval()
    with torch.no_grad():
        weights, indices, logits = router(x)

    print(f"\n  Expert {config.num_experts}   |  Top-k: {config.top_k}")
    print(f"  Input shape: {x.shape}")
    print(f"\n  Routing result (token -> expert):")

    token_labels = ["Token 0", "Token 1", "Token 2", "Token 3", "Token 4", "Token 5"]
    for t in range(6):
        experts_chosen = indices[0, t].tolist()
        expert_weights = [f"{w:.3f}" for w in weights[0, t].tolist()]
        print(f"    {token_labels[t]} -> Expert {experts_chosen}  (weight: {expert_weights})")

    print(f"""
  Key Insight:
    - each token selects Top-{config.top_k} experts out of {config.num_experts}
    - only the selected experts process that token
    - compute cost ~ {config.top_k}/{config.num_experts} of full model!
    """)

    # ---- 2. MoE Layer 시연 ----
    print("-" * 50)
    print("2. MoE Layer = Router + Experts")
    print("-" * 50)

    moe_layer = MoELayer(config)
    moe_layer.eval()

    with torch.no_grad():
        output, aux_loss = moe_layer(x)

    print(f"\n  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Aux Loss (load balancing): {aux_loss.item():.4f}")
    print(f"    -> ideally ~ {1.0/config.num_experts:.4f} (uniform distribution)")

    # ---- 3. Parameter comparison ----
    print("\n" + "-" * 50)
    print("3. Parameter Comparison: Standard FFN vs MoE")
    print("-" * 50)

    # Standard FFN
    standard_ffn = nn.Sequential(
        nn.Linear(config.n_embd, 4 * config.n_embd),
        nn.GELU(),
        nn.Linear(4 * config.n_embd, config.n_embd),
    )
    std_params = sum(p.numel() for p in standard_ffn.parameters())

    # MoE Layer
    moe_params = sum(p.numel() for p in moe_layer.parameters())

    # Compute per token (approximate)
    compute_per_token_std = std_params
    compute_per_token_moe = std_params * config.top_k  # top_k experts activated

    print(f"""
  Standard FFN:
    Parameters: {std_params:,}
    Compute/token: {compute_per_token_std:,} ops (all params used)

  MoE Layer ({config.num_experts} experts, top-{config.top_k}):
    Parameters: {moe_params:,}  ({moe_params/std_params:.1f}x more)
    Compute/token: ~{compute_per_token_moe:,} ops ({config.top_k}/{config.num_experts} experts)

  Trade-off:
    +) Model capacity: {config.num_experts}x more knowledge storage
    +) Compute/token: only {config.top_k}x (not {config.num_experts}x!)
    -) More total parameters (memory cost)
    -) Need load balancing to avoid expert collapse
    """)

    # ---- 4. Full MoE GPT Model ----
    print("-" * 50)
    print("4. Full MoE GPT Model")
    print("-" * 50)

    model = MoEGPTModel(config)
    total_params = sum(p.numel() for p in model.parameters())

    # Standard GPT for comparison
    from dataclasses import dataclass as dc
    std_config = MoEConfig()
    # Count what standard GPT would have
    std_block_ffn = std_params * config.n_layer
    moe_block_ffn = moe_params * config.n_layer
    diff = moe_block_ffn - std_block_ffn

    print(f"\n  MoE GPT Model:")
    print(f"    Total parameters: {total_params:,}")
    print(f"    Experts per layer: {config.num_experts}")
    print(f"    Active experts/token: {config.top_k}")

    # Forward pass test
    input_ids = torch.randint(0, config.vocab_size, (2, 32))
    targets = torch.randint(0, config.vocab_size, (2, 32))

    model.eval()
    with torch.no_grad():
        logits, loss = model(input_ids, targets)

    print(f"\n  Forward pass test:")
    print(f"    Input:  {input_ids.shape}")
    print(f"    Output: {logits.shape}")
    print(f"    Loss:   {loss.item():.4f} (includes aux_loss)")

    # ---- 5. Summary ----
    print(f"""
{'=' * 60}
Summary: What MoE Changes
{'=' * 60}

  Architecture Changes:
  ┌───────────────────────────────────────────────────────┐
  │  Standard Transformer Block (Step 5):                 │
  │    LN -> MHA -> (+) -> LN -> FFN -> (+)              │
  │                                                       │
  │  MoE Transformer Block (Step 8):                      │
  │    LN -> MHA -> (+) -> LN -> [Router->Experts] -> (+)│
  │                               ^^^^^^^^^^^^^^^^        │
  │                               This part changes!      │
  └───────────────────────────────────────────────────────┘

  What stays the same:
    - Self-Attention (Q, K, V, masking - all identical!)
    - Embeddings (token + position)
    - LayerNorm, Residual Connections
    - LM Head, Weight Tying
    - Auto-regressive generation

  What changes:
    - FFN -> Router + multiple Expert FFNs
    - Each token is processed by top-k experts only
    - Load balancing auxiliary loss added to training

  Real-world examples:
    - Mixtral 8x7B: 8 experts, top-2 -> 46.7B params, 12.9B active
    - Switch Transformer: top-1 routing for maximum efficiency
    - DeepSeek-V2: shared + routed experts
""")
