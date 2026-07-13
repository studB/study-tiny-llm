"""
=============================================================================
 Step 3: Self-Attention - 핵심 메커니즘 구현 ⭐
=============================================================================

이 스크립트에서 배우는 것:
  1. Self-Attention의 직관적 이해
  2. Query, Key, Value의 의미와 계산
  3. Attention Score 계산: QK^T / sqrt(d_k)
  4. Causal Mask: 미래 토큰을 볼 수 없게 만들기
  5. Softmax → Attention Weight → Value 가중합
  6. Attention Map 시각화

핵심 직관:
  "나는 오늘 학교에 갔다"에서 "갔다"라는 단어를 예측할 때,
  모든 단어가 동일하게 중요하지 않습니다.
  "학교"와 "나"가 "갔다"에 더 관련이 있죠.

  Self-Attention은 각 토큰이 다른 토큰들에
  "얼마나 주목(attend)할지"를 학습합니다.

수학적 공식:
  Attention(Q, K, V) = softmax(QK^T / √d_k) · V
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# =============================================================================
# 1. Self-Attention을 단계별로 이해하기
# =============================================================================

def self_attention_step_by_step():
    """
    Self-Attention의 각 단계를 아주 작은 예제로 직접 계산합니다.

    설정:
    - 시퀀스 길이 T=4 (토큰 4개)
    - 임베딩 차원 C=8
    - 어텐션 헤드 차원 d_k=8
    """
    print("=" * 60)
    print("⭐ Self-Attention 단계별 구현")
    print("=" * 60)

    torch.manual_seed(42)  # 재현성을 위한 시드 고정

    # --- 설정 ---
    B = 1   # 배치 크기
    T = 4   # 시퀀스 길이 (토큰 4개)
    C = 8   # 임베딩 차원

    # 가상의 임베딩 입력 (실제로는 Step 2의 Embedding 출력)
    x = torch.randn(B, T, C)
    print(f"\n📥 입력 x shape: {x.shape}  → (batch=1, tokens=4, embed_dim=8)")

    # =========================================================================
    # Step 3-1: Q, K, V 선형 변환
    # =========================================================================
    print("\n" + "-" * 50)
    print("Step 3-1: Query, Key, Value 생성")
    print("-" * 50)

    # 선형 변환 레이어 (학습 가능한 가중치)
    W_q = nn.Linear(C, C, bias=False)  # Query 변환
    W_k = nn.Linear(C, C, bias=False)  # Key 변환
    W_v = nn.Linear(C, C, bias=False)  # Value 변환

    Q = W_q(x)  # (B, T, C) → (B, T, C)  Query
    K = W_k(x)  # (B, T, C) → (B, T, C)  Key
    V = W_v(x)  # (B, T, C) → (B, T, C)  Value

    print(f"""
    Q, K, V의 직관적 의미:
    ┌──────────────────────────────────────────────┐
    │ Q (Query) : "나는 어떤 정보를 찾고 있나?"      │
    │ K (Key)   : "나는 어떤 정보를 가지고 있나?"     │
    │ V (Value) : "내가 실제로 전달할 정보는 무엇?"   │
    └──────────────────────────────────────────────┘

    도서관 비유:
    - Q = 내가 찾고 싶은 주제 (검색어)
    - K = 각 책의 제목/태그 (인덱스)
    - V = 각 책의 실제 내용 (데이터)

    Q와 K의 유사도가 높으면 → 그 V에 더 많이 주목!
    """)
    print(f"Q shape: {Q.shape}")
    print(f"K shape: {K.shape}")
    print(f"V shape: {V.shape}")

    # =========================================================================
    # Step 3-2: Attention Score 계산 (QK^T / √d_k)
    # =========================================================================
    print("\n" + "-" * 50)
    print("Step 3-2: Attention Score 계산")
    print("-" * 50)

    d_k = C  # Key의 차원
    # Q @ K^T: 각 Query와 각 Key의 내적(유사도)
    # (B, T, C) @ (B, C, T) → (B, T, T)
    attn_scores = Q @ K.transpose(-2, -1)

    print(f"\nQ @ K^T shape: {attn_scores.shape}  → (batch, tokens, tokens)")
    print(f"\nAttention Score 행렬 (스케일링 전):")
    print(f"  각 값 = Query[i]와 Key[j]의 내적 (유사도)")
    print(attn_scores[0].data)

    # 스케일링: √d_k로 나누기
    # 이유: 차원이 클수록 내적 값이 커져서 softmax가 극단적이 됨
    attn_scores = attn_scores / (d_k ** 0.5)

    print(f"\n왜 √d_k = √{d_k} = {d_k**0.5:.2f}로 나눌까?")
    print(f"  → 차원이 커질수록 내적 값도 커짐")
    print(f"  → softmax 입력이 너무 크면 한 곳에만 집중 (gradient 소실)")
    print(f"  → 적절한 범위로 정규화!")

    # =========================================================================
    # Step 3-3: Causal Mask 적용 (미래 토큰 차단)
    # =========================================================================
    print("\n" + "-" * 50)
    print("Step 3-3: Causal Mask (미래 토큰 차단)")
    print("-" * 50)

    # 하삼각 행렬 마스크 생성
    # True = 볼 수 있음, False = 볼 수 없음
    mask = torch.tril(torch.ones(T, T))

    print(f"\nCausal Mask (1=볼 수 있음, 0=볼 수 없음):")
    print(mask)
    print(f"""
    의미:
    토큰 0: [1, 0, 0, 0] → 자기 자신만 볼 수 있음
    토큰 1: [1, 1, 0, 0] → 토큰 0, 1을 볼 수 있음
    토큰 2: [1, 1, 1, 0] → 토큰 0, 1, 2를 볼 수 있음
    토큰 3: [1, 1, 1, 1] → 모든 토큰을 볼 수 있음

    → 미래 토큰을 보면 "답을 미리 보는 것"이므로 차단!
    → 이것이 "Causal" (인과적) Attention의 핵심
    """)

    # 마스크가 0인 위치를 -무한대로 설정
    # softmax(-inf) = 0 이 되므로 해당 위치의 가중치가 0이 됨
    attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

    print(f"마스크 적용 후 Attention Score:")
    print(attn_scores[0].data)
    print(f"\n  -inf 위치는 softmax 후 0이 됩니다!")

    # =========================================================================
    # Step 3-4: Softmax → Attention Weight
    # =========================================================================
    print("\n" + "-" * 50)
    print("Step 3-4: Softmax → Attention Weight")
    print("-" * 50)

    # 각 행(Query)에 대해 softmax 적용
    attn_weights = F.softmax(attn_scores, dim=-1)

    print(f"\nAttention Weight 행렬:")
    print(attn_weights[0].data)
    print(f"\n각 행의 합 = {attn_weights[0].sum(dim=-1).data}")
    print(f"  → 각 행의 합이 1.0 (확률 분포!)")
    print(f"""
    해석:
    토큰 0이 주목하는 비율: {attn_weights[0, 0].data.tolist()}
      → 자기 자신에게 100% 주목 (과거가 없으므로)

    토큰 3이 주목하는 비율: {[f'{w:.3f}' for w in attn_weights[0, 3].data.tolist()]}
      → 모든 이전 토큰에 분산되어 주목
    """)

    # =========================================================================
    # Step 3-5: Value 가중합 → 최종 출력
    # =========================================================================
    print("-" * 50)
    print("Step 3-5: Value 가중합 → 최종 출력")
    print("-" * 50)

    # (B, T, T) @ (B, T, C) → (B, T, C)
    output = attn_weights @ V

    print(f"\nAttention Weight @ V")
    print(f"  ({attn_weights.shape}) @ ({V.shape}) → {output.shape}")
    print(f"""
    각 토큰의 출력 = 모든 (볼 수 있는) Value의 가중 평균
    가중치는 Attention Weight가 결정

    예: output[토큰3] = w0·V[토큰0] + w1·V[토큰1] + w2·V[토큰2] + w3·V[토큰3]
    """)

    return attn_weights


# =============================================================================
# 2. CausalSelfAttention 클래스 (완전한 구현)
# =============================================================================

class CausalSelfAttention(nn.Module):
    """
    Causal Self-Attention: 위의 단계를 하나의 모듈로 정리한 것.

    이 모듈은 하나의 Attention Head입니다.
    다음 단계(Step 4)에서 여러 개를 병렬로 실행합니다.
    """

    def __init__(self, n_embd, block_size, dropout=0.1):
        """
        Args:
            n_embd: 임베딩 차원 (= d_model)
            block_size: 최대 시퀀스 길이
            dropout: 드롭아웃 비율
        """
        super().__init__()

        # Q, K, V 선형 변환
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        # 출력 프로젝션
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        # Attention 드롭아웃
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal Mask를 buffer로 등록 (학습되지 않는 상수)
        # register_buffer: 모델 저장/로드 시 함께 저장되지만 gradient 계산 안 함
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
                 .view(1, block_size, block_size)
        )

        self.n_embd = n_embd

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, n_embd) 형태의 입력

        Returns:
            output: (batch_size, seq_len, n_embd) 형태의 출력
            attn_weights: (batch_size, seq_len, seq_len) Attention 가중치 (시각화용)
        """
        B, T, C = x.shape

        # 1. Q, K, V 계산
        Q = self.query(x)   # (B, T, C)
        K = self.key(x)     # (B, T, C)
        V = self.value(x)   # (B, T, C)

        # 2. Attention Score: QK^T / √d_k
        attn_scores = Q @ K.transpose(-2, -1) / (C ** 0.5)  # (B, T, T)

        # 3. Causal Mask 적용
        attn_scores = attn_scores.masked_fill(
            self.mask[:, :T, :T] == 0, float('-inf')
        )

        # 4. Softmax → Attention Weight
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, T, T)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. Value 가중합
        output = attn_weights @ V  # (B, T, C)

        # 6. 출력 프로젝션
        output = self.out_proj(output)
        output = self.resid_dropout(output)

        return output, attn_weights


# =============================================================================
# 3. Attention Map 시각화
# =============================================================================

def visualize_attention(attn_weights, tokens=None, title="Self-Attention Map"):
    """
    Attention Weight를 히트맵으로 시각화합니다.

    Args:
        attn_weights: (T, T) 형태의 어텐션 가중치
        tokens: 토큰 문자열 리스트 (축 라벨용)
        title: 그래프 제목
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(attn_weights.detach().numpy(), cmap="Blues", vmin=0, vmax=1)

    if tokens:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right")
        ax.set_yticklabels(tokens)

    ax.set_xlabel("Key (attended to)", fontsize=12)
    ax.set_ylabel("Query (attending)", fontsize=12)
    ax.set_title(title, fontsize=14)

    # 각 셀에 가중치 값 표시
    T = attn_weights.shape[0]
    for i in range(T):
        for j in range(T):
            val = attn_weights[i, j].item()
            if val > 0.01:  # 너무 작은 값은 생략
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9, color=color)

    plt.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()
    filename = "03_attention_map.png"
    plt.savefig(filename, dpi=100, bbox_inches="tight")
    print(f"✅ Attention Map이 '{filename}'에 저장되었습니다.")
    plt.close()


# =============================================================================
# 메인: 실행하면 Self-Attention의 모든 과정을 시연합니다
# =============================================================================

if __name__ == "__main__":
    from transformers import GPT2Tokenizer

    print("🚀 Step 3: Self-Attention 구현\n")

    # 1) 단계별 이해
    step_by_step_weights = self_attention_step_by_step()

    # 2) CausalSelfAttention 클래스 테스트
    print("\n" + "=" * 60)
    print("🔧 CausalSelfAttention 클래스 테스트")
    print("=" * 60)

    n_embd = 64
    block_size = 64

    attention = CausalSelfAttention(n_embd, block_size)

    # 파라미터 수 확인
    total_params = sum(p.numel() for p in attention.parameters())
    print(f"\nSelf-Attention 파라미터 수: {total_params:,}")
    print(f"  W_q: {n_embd}×{n_embd} = {n_embd*n_embd:,}")
    print(f"  W_k: {n_embd}×{n_embd} = {n_embd*n_embd:,}")
    print(f"  W_v: {n_embd}×{n_embd} = {n_embd*n_embd:,}")
    print(f"  W_o: {n_embd}×{n_embd} = {n_embd*n_embd:,}")

    # 실제 텍스트로 테스트
    print("\n" + "=" * 60)
    print("📝 실제 텍스트로 Attention 시각화")
    print("=" * 60)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    text = "The cat sat on the mat"
    token_ids = tokenizer.encode(text)
    token_strs = [tokenizer.decode([t]) for t in token_ids]

    print(f"\n텍스트: \"{text}\"")
    print(f"토큰: {token_strs}")

    # 간단한 임베딩 → Self-Attention
    embedding = nn.Embedding(tokenizer.vocab_size, n_embd)
    input_ids = torch.tensor([token_ids])
    x = embedding(input_ids)

    attention.eval()
    with torch.no_grad():
        output, attn_weights = attention(x)

    print(f"\n입력 shape: {x.shape}")
    print(f"출력 shape: {output.shape}")
    print(f"Attention Weight shape: {attn_weights.shape}")

    # Attention Map 시각화
    visualize_attention(
        attn_weights[0],
        tokens=token_strs,
        title="Self-Attention Map\n(Random Init - Before Training)"
    )

    # 3) 핵심 정리
    print(f"""
{'=' * 60}
📋 Step 3 핵심 정리
{'=' * 60}

Self-Attention이 하는 일:
  1. 각 토큰을 Q, K, V로 변환
  2. Q와 K의 내적으로 "유사도" 계산
  3. Causal Mask로 미래 토큰 차단
  4. Softmax로 확률 분포 생성
  5. V의 가중 평균으로 새로운 표현 생성

결과:
  각 토큰의 출력은 "문맥을 고려한 새로운 표현"
  → 같은 "bank"라도 "river bank"와 "bank account"에서
    Self-Attention 후에는 다른 벡터가 됩니다!

다음 단계:
  이 Attention을 여러 개 병렬로 실행 → Multi-Head Attention
""")
