"""
=============================================================================
 Step 13: LoRA (Low-Rank Adaptation) - 0.1% 파라미터로 파인튜닝
=============================================================================

이 스크립트에서 배우는 것:
  1. 왜 전체 파인튜닝이 비효율적인지
  2. Low-Rank Decomposition의 수학적 원리
  3. LoRA 레이어 구현
  4. 기존 모델에 LoRA 적용하기
  5. 학습 가능 파라미터 수 비교

핵심 직관:
  LLaMA-7B를 파인튜닝하고 싶다면?

  전체 파인튜닝:
    7B(70억) 파라미터 전부 학습 → GPU 메모리 수십 GB 필요

  LoRA:
    원래 가중치는 얼마! (frozen)
    작은 "어댑터"만 학습 → 0.1%의 파라미터만!
    → 일반 GPU 1개로도 가능!

  수학적 원리:
    원래 가중치: W (d × d 행렬, 예: 4096 × 4096)
    LoRA 근사:  W + delta_W = W + B × A

    여기서:
      A: (r × d) 행렬  ← r은 매우 작음 (예: 8)
      B: (d × r) 행렬
      B × A: (d × d)   ← W와 같은 크기이지만, rank가 r!

    파라미터 수:
      원래: d × d = 4096² = 16,777,216
      LoRA: d×r + r×d = 2 × 4096 × 8 = 65,536  (0.4%!)
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# 1. LoRA Linear Layer
# =============================================================================

class LoRALinear(nn.Module):
    """
    LoRA가 적용된 Linear Layer.

    원래: y = W·x
    LoRA: y = W·x + (B·A)·x · (alpha/r)

    W: 원래 가중치 (frozen, 학습 안 함!)
    A: 다운프로젝션 (d_in → r)
    B: 업프로젝션 (r → d_out)
    alpha/r: 스케일링 팩터

    A는 랜덤 가우시안으로 초기화, B는 0으로 초기화
    → 학습 시작 시 delta_W = B·A = 0 → 원래 모델과 동일하게 시작!
    """

    def __init__(self, original_linear, r=8, alpha=16, dropout=0.05):
        """
        Args:
            original_linear: 기존 nn.Linear 레이어
            r: LoRA rank (작을수록 파라미터 적음, 보통 4~64)
            alpha: 스케일링 팩터 (보통 r의 2배)
            dropout: LoRA 드롭아웃
        """
        super().__init__()

        self.original = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        d_in = original_linear.in_features
        d_out = original_linear.out_features

        # 원래 가중치는 얼림! (학습 안 함)
        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

        # LoRA 행렬 A와 B (이것만 학습!)
        self.lora_A = nn.Parameter(torch.randn(r, d_in) * (1 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))  # 0으로 초기화!

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        # 원래 출력 (frozen)
        original_out = self.original(x)

        # LoRA 출력 (학습 가능)
        # x → dropout → A (다운) → B (업) → 스케일링
        lora_out = self.lora_dropout(x)
        lora_out = lora_out @ self.lora_A.T  # (B, T, r)
        lora_out = lora_out @ self.lora_B.T  # (B, T, d_out)
        lora_out = lora_out * self.scaling

        return original_out + lora_out

    def merge(self):
        """
        학습 후 LoRA 가중치를 원래 가중치에 병합.
        → 추론 시 추가 연산 없음! 원래 모델과 동일한 속도!
        """
        with torch.no_grad():
            self.original.weight += (self.lora_B @ self.lora_A) * self.scaling
        return self.original


# =============================================================================
# 2. 모델에 LoRA 적용하기
# =============================================================================

def apply_lora_to_model(model, r=8, alpha=16, target_modules=None):
    """
    기존 모델의 특정 Linear 레이어에 LoRA를 적용합니다.

    Args:
        model: 기존 학습된 모델
        r: LoRA rank
        alpha: 스케일링
        target_modules: LoRA를 적용할 모듈 이름 리스트
                       (None이면 모든 Linear에 적용)

    일반적인 타겟:
      - Attention의 Q, V만 적용 (가장 효율적)
      - 또는 Q, K, V, O 모두
      - FFN에는 보통 적용하지 않음
    """
    lora_params = 0
    frozen_params = 0
    replaced = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 타겟 모듈 필터링
            if target_modules is not None:
                if not any(t in name for t in target_modules):
                    # 타겟이 아닌 레이어는 얼리기만
                    module.weight.requires_grad = False
                    if module.bias is not None:
                        module.bias.requires_grad = False
                    frozen_params += sum(p.numel() for p in module.parameters())
                    continue

            # LoRA 적용
            lora_layer = LoRALinear(module, r=r, alpha=alpha)
            lora_params += lora_layer.lora_A.numel() + lora_layer.lora_B.numel()
            frozen_params += sum(p.numel() for p in module.parameters() if not p.requires_grad)

            # 모듈 교체
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model
            for part in parent_name.split("."):
                if part:
                    parent = getattr(parent, part)
            setattr(parent, child_name, lora_layer)
            replaced.append(name)

    return lora_params, frozen_params, replaced


# =============================================================================
# 3. 데모
# =============================================================================

def demo_low_rank():
    """Low-Rank 근사의 직관을 시각화합니다."""

    print("=" * 60)
    print("1. Low-Rank Approximation Intuition")
    print("=" * 60)

    d = 64  # 행렬 크기

    print(f"""
  Original weight matrix W: {d} x {d} = {d*d:,} parameters

  LoRA decomposes the UPDATE (not W itself):
    delta_W = B @ A

  For different ranks r:
    """)

    print(f"  {'Rank r':>8} | {'A params':>10} | {'B params':>10} | {'Total':>10} | {'vs Original':>12}")
    print(f"  {'-'*58}")

    for r in [1, 2, 4, 8, 16, 32]:
        a_params = r * d
        b_params = d * r
        total = a_params + b_params
        ratio = total / (d * d) * 100
        print(f"  {r:>8} | {a_params:>10,} | {b_params:>10,} | {total:>10,} | {ratio:>10.1f}%")

    print(f"""
  Key insight:
    rank 8 -> only {2*8*d:,} params ({2*8*d/(d*d)*100:.1f}% of original!)
    But can still capture meaningful weight updates.

  Why does this work?
    - Pre-trained weights already encode rich knowledge
    - Fine-tuning only needs SMALL adjustments
    - These adjustments typically have low rank
    - "The update doesn't need to be full rank to be effective"
    """)


def demo_lora_training():
    """LoRA로 간단한 모델을 파인튜닝하는 과정을 시연합니다."""

    print("=" * 60)
    print("3. LoRA Fine-tuning Demo")
    print("=" * 60)

    # 간단한 "사전 학습된" 모델 시뮬레이션
    class SimpleModel(nn.Module):
        def __init__(self, d_model=64, vocab_size=100):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.query = nn.Linear(d_model, d_model, bias=False)
            self.key = nn.Linear(d_model, d_model, bias=False)
            self.value = nn.Linear(d_model, d_model, bias=False)
            self.ffn = nn.Linear(d_model, d_model, bias=False)
            self.head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(self, x):
            x = self.embed(x)
            q, k, v = self.query(x), self.key(x), self.value(x)
            attn = F.softmax(q @ k.transpose(-1, -2) / 8, dim=-1)
            x = attn @ v
            x = self.ffn(x)
            return self.head(x)

    model = SimpleModel()
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n  Original model parameters: {total_params:,}")

    # LoRA 적용 (Q와 V에만!)
    print(f"\n  Applying LoRA to 'query' and 'value' layers (rank=4)...")

    # 수동으로 LoRA 적용 (데모용)
    model.query = LoRALinear(model.query, r=4, alpha=8)
    model.value = LoRALinear(model.value, r=4, alpha=8)

    # 나머지 레이어 얼리기
    for name, param in model.named_parameters():
        if 'lora' not in name:
            param.requires_grad = False

    # 학습 가능/불가능 파라미터 분류
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    print(f"\n  After LoRA:")
    print(f"    Trainable params:  {trainable:,}  (LoRA A & B only)")
    print(f"    Frozen params:     {frozen:,}")
    print(f"    Trainable ratio:   {trainable/(trainable+frozen)*100:.2f}%")

    # 학습 시뮬레이션
    print(f"\n  Training simulation (3 steps):")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3
    )

    for step in range(3):
        x = torch.randint(0, 100, (4, 16))
        targets = torch.randint(0, 100, (4, 16))

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, 100), targets.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"    Step {step+1}: loss = {loss.item():.4f}")

    # 병합 데모
    print(f"\n  Merging LoRA weights back into original model...")
    print(f"  -> After merge: zero overhead at inference time!")


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 13] LoRA (Low-Rank Adaptation)")
    print("=" * 60)

    # 1. Low-Rank 직관
    demo_low_rank()

    # 2. LoRA Linear Layer 데모
    print("=" * 60)
    print("2. LoRA Linear Layer")
    print("=" * 60)

    d_in, d_out = 64, 64
    r = 4

    original = nn.Linear(d_in, d_out, bias=False)
    lora = LoRALinear(original, r=r, alpha=8)

    orig_params = sum(p.numel() for p in [original.weight])
    lora_only = lora.lora_A.numel() + lora.lora_B.numel()

    print(f"\n  Original Linear: {d_in} x {d_out} = {orig_params:,} params")
    print(f"  LoRA (rank={r}): A({r}x{d_in}) + B({d_out}x{r}) = {lora_only:,} params")
    print(f"  Reduction: {orig_params/lora_only:.1f}x fewer trainable params")

    # Forward pass 검증
    x = torch.randn(2, 10, d_in)
    lora.eval()
    with torch.no_grad():
        out = lora(x)

    print(f"\n  Input:  {x.shape}")
    print(f"  Output: {out.shape}")

    # 초기 상태에서 LoRA 출력 = 원래 출력 (B가 0이므로)
    with torch.no_grad():
        orig_out = original(x)
        diff = (out - orig_out).abs().max().item()
    print(f"  Max diff from original (init): {diff:.6f}")
    print(f"  -> Near zero because B is initialized to 0!")

    # 3. 학습 데모
    demo_lora_training()

    # 4. 실제 모델 적용 사례
    print(f"\n" + "=" * 60)
    print("4. LoRA in Practice")
    print("=" * 60)

    models = [
        ("LLaMA-7B",  "Q,V",     7_000_000_000, 4,  4_194_304),
        ("LLaMA-7B",  "Q,K,V,O", 7_000_000_000, 8,  8_388_608),
        ("LLaMA-13B", "Q,V",    13_000_000_000, 8,  6_553_600),
        ("LLaMA-70B", "Q,V",    70_000_000_000, 16, 20_971_520),
    ]

    print(f"\n  {'Model':<12} | {'Target':>10} | {'Rank':>5} | {'LoRA Params':>12} | {'vs Full':>8}")
    print(f"  {'-'*56}")

    for name, target, full, rank, lora_p in models:
        ratio = lora_p / full * 100
        print(f"  {name:<12} | {target:>10} | {rank:>5} | {lora_p:>12,} | {ratio:>6.2f}%")

    # 5. Summary
    print(f"""
{'=' * 60}
Summary: LoRA
{'=' * 60}

  Core idea:
    W_new = W_original + B @ A  (B: d_out x r, A: r x d_in)
    - W_original: frozen (no gradient!)
    - B, A: trainable (tiny!)
    - At init: B=0 -> delta_W=0 -> start from pretrained model

  What changes:
    - Linear layers get parallel LoRA path (A -> B)
    - Only LoRA params receive gradients
    - Original weights are frozen

  Benefits:
    - Train 0.1~1% of parameters -> 10-100x less GPU memory
    - Multiple LoRA adapters can share one base model
    - After training, merge into original -> zero inference overhead
    - Can be combined: LoRA + Quantization = QLoRA (even cheaper!)

  Common targets:
    - Attention Q, V (most effective)
    - Attention Q, K, V, O (slightly better)
    - FFN layers (less common)
""")
