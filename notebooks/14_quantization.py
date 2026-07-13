"""
=============================================================================
 Step 14: Quantization (양자화) - 모델 압축의 핵심
=============================================================================

이 스크립트에서 배우는 것:
  1. float32 → float16 → int8 → int4 데이터 타입의 차이
  2. Absmax Quantization 구현 (가장 기본적인 방식)
  3. 양자화 전후 모델 크기 & 정확도 비교
  4. 양자화된 Linear Layer 구현

핵심 직관:
  LLaMA-7B의 가중치: 7B × 4 bytes (float32) = 28 GB
  → GPU 메모리에 안 들어감!

  양자화:
    float32 (32비트) → int8 (8비트):  28 GB → 7 GB   (4배 절약)
    float32 (32비트) → int4 (4비트):  28 GB → 3.5 GB  (8배 절약!)

  어떻게?
    실수 값 [-1.5, 0.7, -0.3, 1.2]
    → 정수로 변환 [-127, 59, -25, 102]  (int8: -128~127)
    → 저장 공간 1/4!
    → 추론 시 다시 실수로 복원하여 계산
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time


# =============================================================================
# 1. 데이터 타입 비교
# =============================================================================

def demo_data_types():
    """각 데이터 타입의 특성을 비교합니다."""

    print("=" * 60)
    print("1. Data Types Comparison")
    print("=" * 60)

    print(f"""
  ┌──────────┬──────┬────────────────────┬────────────────────┐
  | Type     | Bits | Range              | Model Size (7B)    |
  +──────────+──────+────────────────────+────────────────────+
  | float32  | 32   | +/- 3.4 x 10^38   | 28.0 GB            |
  | float16  | 16   | +/- 65504          | 14.0 GB            |
  | bfloat16 | 16   | +/- 3.4 x 10^38   | 14.0 GB            |
  | int8     |  8   | -128 ~ 127         |  7.0 GB            |
  | int4     |  4   | -8 ~ 7             |  3.5 GB            |
  +──────────+──────+────────────────────+────────────────────+
    """)

    # 실제 텐서로 확인
    x = torch.tensor([0.1234, -0.5678, 1.2345, -0.0001, 3.14159])

    print(f"  Original (float32): {x.tolist()}")
    print(f"  float16:            {x.half().float().tolist()}")
    print(f"  bfloat16:           {x.bfloat16().float().tolist()}")

    print(f"""
  Key differences:
    float16: higher precision, smaller range -> can overflow
    bfloat16: lower precision, same range as float32 -> safer for training
    int8: discrete values only -> need quantization scheme
    """)


# =============================================================================
# 2. Absmax Quantization (가장 기본적인 방식)
# =============================================================================

def absmax_quantize(tensor, n_bits=8):
    """
    Absmax Quantization: 가장 간단한 양자화 방식.

    원리:
      1. 텐서의 절대값 최대치를 찾음
      2. 이 값을 int 범위의 최대치에 매핑
      3. 모든 값을 이 비율로 스케일링하여 정수로 변환

    예시 (int8, 범위 -128~127):
      가중치: [-1.5, 0.7, -0.3, 1.2]
      absmax = 1.5
      scale = 127 / 1.5 = 84.67
      양자화: [-127, 59, -25, 102]
      복원:   [-1.5, 0.697, -0.295, 1.204]  (약간의 오차!)
    """
    # 양자화 범위
    q_max = 2 ** (n_bits - 1) - 1   # int8: 127

    # 스케일 계산
    absmax = tensor.abs().max()
    scale = absmax / q_max

    # 양자화: 실수 → 정수
    quantized = torch.round(tensor / scale).to(torch.int8)

    return quantized, scale


def absmax_dequantize(quantized, scale):
    """양자화된 텐서를 다시 실수로 복원합니다."""
    return quantized.float() * scale


def demo_quantization():
    """양자화 과정을 단계별로 보여줍니다."""

    print("=" * 60)
    print("2. Absmax Quantization Step-by-Step")
    print("=" * 60)

    # 예시 가중치
    weights = torch.tensor([-1.5, 0.7, -0.3, 1.2, 0.0, -0.8, 0.5, 1.0])

    print(f"\n  Original weights (float32): {weights.tolist()}")
    print(f"  Storage: {weights.numel() * 4} bytes ({weights.numel()} x 4 bytes)")

    # 양자화
    quantized, scale = absmax_quantize(weights, n_bits=8)

    print(f"\n  Absmax: {weights.abs().max().item()}")
    print(f"  Scale:  {scale.item():.6f}")
    print(f"  Quantized (int8): {quantized.tolist()}")
    print(f"  Storage: {quantized.numel() * 1} bytes + scale ({quantized.numel()} x 1 byte)")

    # 복원
    dequantized = absmax_dequantize(quantized, scale)

    print(f"\n  Dequantized: {[f'{v:.4f}' for v in dequantized.tolist()]}")

    # 오차 분석
    error = (weights - dequantized).abs()
    print(f"  Error:        {[f'{e:.4f}' for e in error.tolist()]}")
    print(f"  Max error:    {error.max().item():.4f}")
    print(f"  Mean error:   {error.mean().item():.4f}")

    print(f"\n  Compression: {weights.numel() * 4} -> {quantized.numel() * 1 + 4} bytes")
    print(f"  Ratio: {weights.numel() * 4 / (quantized.numel() * 1 + 4):.1f}x smaller!")


# =============================================================================
# 3. 양자화된 Linear Layer
# =============================================================================

class QuantizedLinear(nn.Module):
    """
    양자화된 Linear Layer.

    가중치를 int8로 저장하고, 추론 시 복원하여 계산합니다.

    흐름:
      학습 후: float32 가중치 → 양자화 → int8 저장
      추론 시: int8 가중치 → 복원(dequantize) → float32 연산
    """

    def __init__(self, original_linear, n_bits=8):
        super().__init__()

        weight = original_linear.weight.data

        # 양자화
        q_max = 2 ** (n_bits - 1) - 1
        absmax = weight.abs().max()
        scale = absmax / q_max

        quantized_weight = torch.round(weight / scale).to(torch.int8)

        # int8 가중치를 buffer로 저장 (학습 안 함)
        self.register_buffer("quantized_weight", quantized_weight)
        self.register_buffer("scale", scale)

        # bias 처리
        if original_linear.bias is not None:
            self.register_buffer("bias", original_linear.bias.data)
        else:
            self.bias = None

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

    def forward(self, x):
        # 복원: int8 → float32
        weight = self.quantized_weight.float() * self.scale
        # 연산
        return F.linear(x, weight, self.bias)


# =============================================================================
# 4. 모델 레벨 양자화
# =============================================================================

def quantize_model(model, n_bits=8):
    """모델의 모든 Linear 레이어를 양자화합니다."""

    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, QuantizedLinear(module, n_bits))
        elif len(list(module.children())) > 0:
            quantize_model(module, n_bits)

    return model


def compare_model_size(original_model, quantized_model):
    """양자화 전후 모델 크기를 비교합니다."""

    def get_size(model):
        total_bytes = 0
        for name, param in model.named_parameters():
            total_bytes += param.numel() * param.element_size()
        for name, buf in model.named_buffers():
            total_bytes += buf.numel() * buf.element_size()
        return total_bytes

    orig_size = get_size(original_model)
    quant_size = get_size(quantized_model)

    return orig_size, quant_size


# =============================================================================
# 5. 정확도 비교
# =============================================================================

def accuracy_comparison():
    """양자화 전후 출력 차이를 측정합니다."""

    print("=" * 60)
    print("4. Accuracy: Original vs Quantized")
    print("=" * 60)

    d = 64

    # 원래 Linear
    original = nn.Linear(d, d, bias=False)
    original.eval()

    # 양자화 버전
    quantized = QuantizedLinear(original, n_bits=8)

    # 테스트 입력
    x = torch.randn(10, 32, d)

    with torch.no_grad():
        orig_out = original(x)
        quant_out = quantized(x)

    diff = (orig_out - quant_out).abs()

    print(f"\n  Input shape: {x.shape}")
    print(f"  Max absolute error:  {diff.max().item():.6f}")
    print(f"  Mean absolute error: {diff.mean().item():.6f}")
    print(f"  Relative error:      {(diff / orig_out.abs().clamp(min=1e-8)).mean().item()*100:.4f}%")

    # int4 비교
    quantized_4bit = QuantizedLinear(original, n_bits=4)
    with torch.no_grad():
        quant4_out = quantized_4bit(x)

    diff4 = (orig_out - quant4_out).abs()

    print(f"\n  int8 vs int4 comparison:")
    print(f"    int8 mean error: {diff.mean().item():.6f}")
    print(f"    int4 mean error: {diff4.mean().item():.6f}")
    print(f"    -> int4 has {diff4.mean().item()/diff.mean().item():.1f}x more error")
    print(f"    -> But uses half the memory!")


# =============================================================================
# 6. Speed comparison
# =============================================================================

def speed_comparison():
    """양자화 전후 추론 속도를 비교합니다."""

    print("\n" + "=" * 60)
    print("5. Speed: Original vs Quantized")
    print("=" * 60)

    d = 256  # 약간 큰 차원

    original = nn.Linear(d, d, bias=False)
    quantized = QuantizedLinear(original, n_bits=8)
    original.eval()

    x = torch.randn(4, 64, d)

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = original(x)
            _ = quantized(x)

    # Benchmark
    n_runs = 100

    start = time.perf_counter()
    for _ in range(n_runs):
        with torch.no_grad():
            _ = original(x)
    orig_time = (time.perf_counter() - start) / n_runs

    start = time.perf_counter()
    for _ in range(n_runs):
        with torch.no_grad():
            _ = quantized(x)
    quant_time = (time.perf_counter() - start) / n_runs

    orig_bytes = sum(p.numel() * p.element_size() for p in original.parameters())
    quant_bytes = 0
    for buf in quantized.buffers():
        quant_bytes += buf.numel() * buf.element_size()

    print(f"\n  {'':>20} | {'float32':>10} | {'int8':>10}")
    print(f"  {'-'*45}")
    print(f"  {'Time (ms)':>20} | {orig_time*1000:>10.3f} | {quant_time*1000:>10.3f}")
    print(f"  {'Memory':>20} | {orig_bytes:>8} B | {quant_bytes:>8} B")
    print(f"  {'Compression':>20} | {'1x':>10} | {orig_bytes/quant_bytes:>9.1f}x")

    print(f"""
  Note: On CPU, quantized inference may be SLOWER because of
  dequantize overhead. The real benefit comes from:
    1. Reduced memory -> larger models fit in GPU/RAM
    2. GPU int8 kernels -> actual speedup on GPU
    3. Reduced memory bandwidth -> faster on memory-bound ops
    """)


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("[Step 14] Quantization")
    print("=" * 60)

    # 1. 데이터 타입
    demo_data_types()

    # 2. 양자화 과정
    demo_quantization()

    # 3. QuantizedLinear
    print("\n" + "=" * 60)
    print("3. Quantized Linear Layer")
    print("=" * 60)

    original = nn.Linear(64, 64, bias=False)
    quantized = QuantizedLinear(original, n_bits=8)

    orig_bytes = original.weight.numel() * original.weight.element_size()
    quant_bytes = quantized.quantized_weight.numel() * quantized.quantized_weight.element_size()
    quant_bytes += quantized.scale.element_size()

    print(f"\n  Original:  {orig_bytes:,} bytes (float32)")
    print(f"  Quantized: {quant_bytes:,} bytes (int8 + scale)")
    print(f"  Compression: {orig_bytes/quant_bytes:.1f}x")

    # 4. 정확도
    accuracy_comparison()

    # 5. 속도
    speed_comparison()

    # 6. Summary
    print(f"""
{'=' * 60}
Summary: Quantization
{'=' * 60}

  Core idea:
    float32 weights -> int8/int4 -> smaller, sometimes faster

  Types of quantization:
    - Post-Training Quantization (PTQ): quantize after training
    - Quantization-Aware Training (QAT): simulate quantization during training
    - GPTQ: advanced PTQ for LLMs (layer-by-layer optimization)
    - AWQ: activation-aware weight quantization
    - GGUF/GGML: CPU-optimized quantization format

  What changes in the model:
    - nn.Linear weights: float32 -> int8/int4
    - Forward pass: dequantize -> compute -> (re-quantize if needed)
    - Nothing else changes!

  Practical impact:
    ┌──────────┬──────────┬───────────┬──────────────┐
    | Bits     | LLaMA-7B | LLaMA-13B | LLaMA-70B    |
    +──────────+──────────+───────────+──────────────+
    | float32  | 28 GB    | 52 GB     | 280 GB       |
    | float16  | 14 GB    | 26 GB     | 140 GB       |
    | int8     |  7 GB    | 13 GB     |  70 GB       |
    | int4     | 3.5 GB   | 6.5 GB    |  35 GB       |
    +──────────+──────────+───────────+──────────────+

  Combinations:
    - QLoRA = Quantization (4-bit) + LoRA (Step 13)
    - -> Fine-tune 70B model on a single 24GB GPU!
""")
