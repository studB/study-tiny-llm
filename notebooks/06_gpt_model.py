"""
=============================================================================
 Step 6: GPT 모델 조립 - 모든 부품을 하나로!
=============================================================================

이 스크립트에서 배우는 것:
  1. 지금까지 만든 모든 구성요소를 하나의 모델로 조립
  2. 전체 GPT 모델의 구조 이해
  3. 파라미터 수 계산 및 분석
  4. Forward pass 검증

GPT 모델의 전체 구조:
  Token IDs → Embedding → Transformer Blocks × N → LayerNorm → Linear → Logits

  ┌─────────────────────────────────────────────────────┐
  │  Token Embedding + Position Embedding               │
  │  ↓                                                  │
  │  Dropout                                            │
  │  ↓                                                  │
  │  ┌─ Transformer Block 1 ─┐                         │
  │  │  LN → MHA → (+) → LN → FFN → (+)              │
  │  └───────────────────────┘                         │
  │  ↓                                                  │
  │  ┌─ Transformer Block 2 ─┐                         │
  │  │  LN → MHA → (+) → LN → FFN → (+)              │
  │  └───────────────────────┘                         │
  │  ↓                                                  │
  │  Final LayerNorm                                    │
  │  ↓                                                  │
  │  Linear (n_embd → vocab_size) ← "LM Head"          │
  │  ↓                                                  │
  │  Logits (각 토큰 위치에서 다음 토큰의 확률 분포)      │
  └─────────────────────────────────────────────────────┘
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# =============================================================================
# 1. 모델 설정 (Config)
# =============================================================================

@dataclass
class GPTConfig:
    """
    GPT 모델의 모든 하이퍼파라미터를 한 곳에서 관리합니다.

    dataclass를 사용하면 설정값을 깔끔하게 정의할 수 있습니다.
    """
    vocab_size: int = 50257    # GPT-2 토크나이저 어휘 크기
    block_size: int = 64       # 최대 시퀀스 길이 (CPU용 축소)
    n_embd: int = 64           # 임베딩 차원 (CPU용 축소)
    n_head: int = 4            # 어텐션 헤드 수
    n_layer: int = 2           # 트랜스포머 블록 수 (CPU용 축소)
    dropout: float = 0.1       # 드롭아웃 비율


# =============================================================================
# 2. 구성 요소들 (이전 단계에서 만든 것들)
# =============================================================================

class MultiHeadAttention(nn.Module):
    """Multi-Head Causal Self-Attention (Step 4)"""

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

        attn_scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn_scores = attn_scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = (attn_weights @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network (Step 5)"""

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Transformer Block: LN → MHA → (+) → LN → FFN → (+) (Step 5)"""

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ffn = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# =============================================================================
# 3. 완전한 GPT 모델
# =============================================================================

class GPTModel(nn.Module):
    """
    완전한 GPT (Generative Pre-trained Transformer) 모델.

    Step 1~5에서 만든 모든 구성요소를 조립한 최종 모델입니다.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # ---- Embedding 층 (Step 2) ----
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.emb_dropout = nn.Dropout(config.dropout)

        # ---- Transformer Blocks (Step 5) ----
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer)
        ])

        # ---- 최종 Layer Normalization ----
        self.ln_final = nn.LayerNorm(config.n_embd)

        # ---- LM Head: 임베딩 → 어휘 확률 분포 ----
        # n_embd 차원의 벡터를 vocab_size 차원으로 변환
        # → 각 위치에서 "다음 토큰이 뭘까?"에 대한 확률 분포
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight Tying: 토큰 임베딩 가중치를 LM Head와 공유
        # → 파라미터 수 절약 + 성능 향상!
        # → "토큰→벡터"와 "벡터→토큰"이 같은 가중치를 사용
        self.token_embedding.weight = self.lm_head.weight

        # 가중치 초기화
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Xavier/He 초기화보다 간단한 정규분포 초기화 (GPT-2 스타일)"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, targets=None):
        """
        Args:
            token_ids: (B, T) 입력 토큰 ID
            targets: (B, T) 정답 토큰 ID (학습 시에만)

        Returns:
            logits: (B, T, vocab_size) 각 위치의 다음 토큰 확률 (로짓)
            loss: Cross-Entropy 손실값 (targets가 주어진 경우)
        """
        B, T = token_ids.shape
        assert T <= self.config.block_size, \
            f"시퀀스 길이({T})가 block_size({self.config.block_size})를 초과합니다"

        # ---- Step 1: Embedding ----
        # 토큰 임베딩 + 위치 임베딩
        tok_emb = self.token_embedding(token_ids)        # (B, T, n_embd)
        pos_emb = self.position_embedding(
            torch.arange(T, device=token_ids.device)     # (T,)
        )                                                 # (T, n_embd)
        x = self.emb_dropout(tok_emb + pos_emb)         # (B, T, n_embd)

        # ---- Step 2: Transformer Blocks ----
        for block in self.blocks:
            x = block(x)                                  # (B, T, n_embd)

        # ---- Step 3: Final LayerNorm + LM Head ----
        x = self.ln_final(x)                              # (B, T, n_embd)
        logits = self.lm_head(x)                          # (B, T, vocab_size)

        # ---- 손실 계산 (학습 시) ----
        loss = None
        if targets is not None:
            # Cross-Entropy Loss
            # logits를 (B*T, vocab_size), targets를 (B*T)로 reshape
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=1.0, top_k=None):
        """
        텍스트 생성 (Auto-regressive Generation).

        한 토큰씩 생성하여 이어붙이는 방식:
          [The, cat] → 모델 → [sat] (예측)
          [The, cat, sat] → 모델 → [on] (예측)
          [The, cat, sat, on] → 모델 → [the] (예측)
          ...

        Args:
            token_ids: (B, T) 시작 토큰들
            max_new_tokens: 생성할 토큰 수
            temperature: 높을수록 다양한 출력 (1.0=기본, 0.1=보수적, 2.0=창의적)
            top_k: 상위 k개 토큰에서만 샘플링
        """
        self.eval()
        for _ in range(max_new_tokens):
            # block_size를 초과하면 뒤에서 자르기
            context = token_ids[:, -self.config.block_size:]

            # Forward pass
            logits, _ = self(context)

            # 마지막 위치의 logits만 사용 (다음 토큰 예측)
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)

            # Top-k 샘플링
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float('-inf')

            # Softmax → 확률 분포
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)

            # 확률 분포에서 샘플링
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # 생성된 토큰을 이어붙이기
            token_ids = torch.cat([token_ids, next_token], dim=1)  # (B, T+1)

        return token_ids


# =============================================================================
# 4. 파라미터 수 분석
# =============================================================================

def analyze_parameters(model, config):
    """모델의 파라미터 수를 구성요소별로 분석합니다."""

    print("=" * 60)
    print("📊 모델 파라미터 분석")
    print("=" * 60)

    total = sum(p.numel() for p in model.parameters())
    # Weight Tying 때문에 실제 학습 파라미터는 다름
    unique_params = sum(p.numel() for p in model.parameters()) - \
                    model.token_embedding.weight.numel()  # lm_head와 공유

    emb_params = model.token_embedding.weight.numel() + \
                 model.position_embedding.weight.numel()

    block_params = sum(p.numel() for p in model.blocks.parameters())
    ln_params = sum(p.numel() for p in model.ln_final.parameters())

    print(f"\n모델 설정:")
    print(f"  vocab_size: {config.vocab_size:,}")
    print(f"  block_size: {config.block_size}")
    print(f"  n_embd:     {config.n_embd}")
    print(f"  n_head:     {config.n_head}")
    print(f"  n_layer:    {config.n_layer}")

    print(f"\n파라미터 수 (구성요소별):")
    print(f"  토큰 임베딩:     {model.token_embedding.weight.numel():>10,}  ({config.vocab_size}×{config.n_embd})")
    print(f"  위치 임베딩:     {model.position_embedding.weight.numel():>10,}  ({config.block_size}×{config.n_embd})")
    print(f"  Transformer:    {block_params:>10,}  ({config.n_layer}개 블록)")
    print(f"  Final LN:       {ln_params:>10,}")
    print(f"  LM Head:        (Weight Tying - 토큰 임베딩과 공유)")
    print(f"  ─────────────────────────────")
    print(f"  고유 파라미터:   {unique_params:>10,}")
    print(f"  총 파라미터:     {total:>10,}  (LM Head 포함)")

    # 메모리 추정 (float32 기준)
    memory_mb = total * 4 / (1024 * 1024)
    print(f"\n💾 예상 메모리 사용량: ~{memory_mb:.1f} MB (float32)")

    return total


# =============================================================================
# 메인: 실행하면 전체 GPT 모델을 조립하고 테스트합니다
# =============================================================================

if __name__ == "__main__":
    from transformers import GPT2Tokenizer

    print("🚀 Step 6: GPT 모델 조립\n")

    # 1) 모델 생성
    config = GPTConfig()
    model = GPTModel(config)

    # 2) 파라미터 분석
    analyze_parameters(model, config)

    # 3) Forward Pass 테스트
    print("\n" + "=" * 60)
    print("🔧 Forward Pass 테스트")
    print("=" * 60)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    text = "Once upon a time there was a little"
    token_ids = tokenizer.encode(text)
    input_ids = torch.tensor([token_ids])

    print(f"\n입력 텍스트: \"{text}\"")
    print(f"토큰 수: {len(token_ids)}")

    model.eval()
    with torch.no_grad():
        logits, _ = model(input_ids)

    print(f"\n입력 shape: {input_ids.shape}  → (batch, seq_len)")
    print(f"출력 shape: {logits.shape}  → (batch, seq_len, vocab_size)")
    print(f"  → 각 위치에서 {config.vocab_size}개 토큰에 대한 확률 분포!")

    # 마지막 위치에서 가장 확률 높은 토큰 확인
    last_logits = logits[0, -1, :]  # 마지막 위치
    top5_probs, top5_ids = torch.topk(F.softmax(last_logits, dim=-1), 5)

    print(f"\n마지막 위치에서 Top-5 예측 (학습 전 - 랜덤):")
    for prob, tid in zip(top5_probs, top5_ids):
        token_str = tokenizer.decode([tid.item()])
        print(f'  "{token_str}" → {prob.item():.4f}')

    # 4) 텍스트 생성 테스트 (학습 전)
    print("\n" + "=" * 60)
    print("📝 텍스트 생성 테스트 (학습 전 - 랜덤)")
    print("=" * 60)

    start_tokens = torch.tensor([tokenizer.encode("Once upon")])
    generated = model.generate(start_tokens, max_new_tokens=20, temperature=1.0, top_k=50)
    generated_text = tokenizer.decode(generated[0].tolist())

    print(f"\n프롬프트: \"Once upon\"")
    print(f"생성 결과: \"{generated_text}\"")
    print(f"  → 학습 전이므로 의미 없는 텍스트가 나옵니다!")
    print(f"  → Step 7에서 학습 후 다시 생성해봅시다!")

    # 5) 핵심 정리
    print(f"""
{'=' * 60}
📋 Step 6 핵심 정리
{'=' * 60}

GPT 모델 전체 구조:
  Token IDs (정수)
    → Token Embedding + Position Embedding (벡터)
    → Transformer Block × {config.n_layer}
    → Final LayerNorm
    → LM Head (vocab_size 차원 로짓)
    → Softmax → 다음 토큰 확률 분포

핵심 기법:
  - Weight Tying: 토큰 임베딩과 LM Head 가중치 공유 (파라미터 절약)
  - Pre-Norm: LayerNorm을 Attention/FFN 앞에 배치 (안정적 학습)
  - Auto-regressive Generation: 한 토큰씩 순차 생성

다음 단계:
  이 모델을 TinyStories 데이터로 학습시키고,
  학습 전/후의 생성 결과를 비교합니다!
""")
