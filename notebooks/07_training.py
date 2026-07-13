"""
=============================================================================
 Step 7: 학습 & 텍스트 생성 - 모든 것을 합쳐 실제로 학습시키기!
=============================================================================

이 스크립트에서 배우는 것:
  1. Cross-Entropy Loss로 Next Token Prediction 학습
  2. AdamW 옵티마이저와 Learning Rate Scheduler
  3. 학습 루프 구현 (loss 추적, 주기적 샘플 생성)
  4. Temperature & Top-k 샘플링을 이용한 텍스트 생성
  5. 학습 전/후 생성 결과 비교

핵심 개념:
  학습 = "모델이 다음 토큰을 더 잘 예측하도록 가중치를 조정하는 과정"

  1. 모델에 텍스트를 넣음: "Once upon a time"
  2. 모델이 예측: "there" (정답: "there")  → OK!
  3. 모델이 예측: "banana" (정답: "was")   → 틀림! 가중치 조정!
  4. 이 과정을 수만 번 반복 → 점점 더 자연스러운 텍스트 생성
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from datasets import load_dataset
from dataclasses import dataclass
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import math


# =============================================================================
# 1. 모델 & 데이터 (Step 1~6에서 구현한 것들)
# =============================================================================

@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 64
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    dropout: float = 0.1


class MultiHeadAttention(nn.Module):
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


class FeedForward(nn.Module):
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


class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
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
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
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


class TinyStoriesDataset(Dataset):
    def __init__(self, stories, tokenizer, block_size=64):
        self.examples = []
        for story in stories:
            token_ids = tokenizer.encode(story)
            for i in range(0, len(token_ids) - block_size, block_size):
                chunk = token_ids[i : i + block_size + 1]
                if len(chunk) == block_size + 1:
                    self.examples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        chunk = self.examples[idx]
        return chunk[:-1], chunk[1:]


# =============================================================================
# 2. 학습 설정
# =============================================================================

@dataclass
class TrainConfig:
    """학습 하이퍼파라미터"""
    num_stories: int = 1000       # 사용할 스토리 수
    batch_size: int = 8           # 배치 크기 (CPU 환경)
    num_epochs: int = 3           # 에폭 수
    learning_rate: float = 3e-4   # 학습률
    weight_decay: float = 0.01    # 가중치 감쇠 (AdamW)
    warmup_steps: int = 50        # Learning Rate Warmup 스텝
    log_interval: int = 20        # 로그 출력 간격
    sample_interval: int = 100    # 샘플 생성 간격


# =============================================================================
# 3. Learning Rate Scheduler
# =============================================================================

def get_lr(step, warmup_steps, max_steps, max_lr, min_lr=1e-5):
    """
    Cosine Annealing with Warmup.

    1) Warmup 구간: 0 → max_lr로 선형 증가
    2) Decay 구간: max_lr → min_lr로 코사인 감소

    왜 Warmup?
    → 학습 초기에 갑자기 큰 learning rate를 적용하면
      가중치가 불안정해질 수 있음. 천천히 올리면 안정적!
    """
    if step < warmup_steps:
        # 선형 Warmup
        return max_lr * (step / warmup_steps)
    elif step > max_steps:
        return min_lr
    else:
        # Cosine Decay
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# =============================================================================
# 4. 메인 학습 함수
# =============================================================================

def train():
    """TinyStories 데이터로 GPT 모델을 학습합니다."""

    model_config = GPTConfig()
    train_config = TrainConfig()

    print("=" * 60)
    print("🚀 GPT 모델 학습 시작!")
    print("=" * 60)

    # ---- 토크나이저 로드 ----
    print("\n📦 토크나이저 로딩...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    # ---- 데이터 로드 ----
    print(f"📚 TinyStories 데이터 로딩... ({train_config.num_stories}개)")
    dataset_stream = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    stories = []
    for i, example in enumerate(dataset_stream):
        if i >= train_config.num_stories:
            break
        stories.append(example["text"])
    print(f"   ✅ {len(stories)}개 스토리 로딩 완료")

    # ---- Dataset & DataLoader ----
    dataset = TinyStoriesDataset(stories, tokenizer, model_config.block_size)
    dataloader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        drop_last=True,
    )
    print(f"   ✅ {len(dataset)}개 학습 샘플 생성")
    print(f"   배치 크기: {train_config.batch_size}")
    print(f"   배치 수/에폭: {len(dataloader)}")

    # ---- 모델 생성 ----
    model = GPTModel(model_config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 모델 생성 완료:")
    print(f"   파라미터 수: {total_params:,}")
    print(f"   메모리: ~{total_params * 4 / 1024 / 1024:.1f} MB")

    # ---- 학습 전 샘플 생성 ----
    print("\n" + "=" * 60)
    print("📝 학습 전 텍스트 생성 (랜덤)")
    print("=" * 60)

    prompts = ["Once upon a time", "The little girl", "One day"]
    for prompt in prompts:
        start_ids = torch.tensor([tokenizer.encode(prompt)])
        generated = model.generate(start_ids, max_new_tokens=30, temperature=0.8, top_k=50)
        text = tokenizer.decode(generated[0].tolist())
        print(f'\n  "{prompt}..." → "{text}"')

    # ---- 옵티마이저 ----
    # AdamW: Adam + Weight Decay (가중치 정규화)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    max_steps = len(dataloader) * train_config.num_epochs

    # ---- 학습 루프 ----
    print("\n" + "=" * 60)
    print(f"🏋️ 학습 시작! (총 {train_config.num_epochs} 에폭, {max_steps} 스텝)")
    print("=" * 60)

    losses = []
    step = 0
    start_time = time.time()

    for epoch in range(train_config.num_epochs):
        model.train()
        epoch_loss = 0
        num_batches = 0

        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{train_config.num_epochs}")

        for x, y in progress:
            # ---- Learning Rate 스케줄링 ----
            lr = get_lr(step, train_config.warmup_steps, max_steps, train_config.learning_rate)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # ---- Forward Pass ----
            logits, loss = model(x, targets=y)

            # ---- Backward Pass ----
            optimizer.zero_grad()    # 이전 그래디언트 초기화
            loss.backward()          # 그래디언트 계산
            # Gradient Clipping: 그래디언트 폭발 방지
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()         # 가중치 업데이트

            # ---- 기록 ----
            losses.append(loss.item())
            epoch_loss += loss.item()
            num_batches += 1
            step += 1

            # 진행 표시줄 업데이트
            progress.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{lr:.2e}',
                'avg': f'{epoch_loss/num_batches:.4f}'
            })

            # ---- 주기적 샘플 생성 ----
            if step % train_config.sample_interval == 0:
                model.eval()
                prompt = "Once upon a time"
                start_ids = torch.tensor([tokenizer.encode(prompt)])
                generated = model.generate(start_ids, max_new_tokens=30, temperature=0.8, top_k=50)
                text = tokenizer.decode(generated[0].tolist())
                tqdm.write(f'\n  📝 [Step {step}] "{text}"\n')
                model.train()

        avg_loss = epoch_loss / num_batches
        elapsed = time.time() - start_time
        print(f"\n  Epoch {epoch+1} 완료: 평균 loss = {avg_loss:.4f}, 경과 시간 = {elapsed:.1f}초")

    total_time = time.time() - start_time
    print(f"\n✅ 학습 완료! 총 소요 시간: {total_time:.1f}초 ({total_time/60:.1f}분)")

    # ---- 학습 후 샘플 생성 ----
    print("\n" + "=" * 60)
    print("📝 학습 후 텍스트 생성")
    print("=" * 60)

    model.eval()
    for prompt in prompts:
        start_ids = torch.tensor([tokenizer.encode(prompt)])
        generated = model.generate(start_ids, max_new_tokens=50, temperature=0.8, top_k=50)
        text = tokenizer.decode(generated[0].tolist())
        print(f'\n  "{prompt}..." →')
        print(f'  "{text}"')

    # ---- 다양한 Temperature 비교 ----
    print("\n" + "=" * 60)
    print("🌡️ Temperature 비교")
    print("=" * 60)

    prompt = "The little cat"
    start_ids = torch.tensor([tokenizer.encode(prompt)])

    for temp in [0.3, 0.8, 1.5]:
        generated = model.generate(start_ids, max_new_tokens=30, temperature=temp, top_k=50)
        text = tokenizer.decode(generated[0].tolist())
        label = "보수적" if temp < 0.5 else ("균형" if temp < 1.0 else "창의적")
        print(f'\n  Temperature={temp} ({label}):')
        print(f'  "{text}"')

    # ---- Loss 그래프 ----
    plot_training_loss(losses)

    # ---- 최종 요약 ----
    print(f"""
{'=' * 60}
📋 학습 완료 요약
{'=' * 60}

모델 설정:
  n_embd={model_config.n_embd}, n_head={model_config.n_head}, n_layer={model_config.n_layer}
  block_size={model_config.block_size}, vocab_size={model_config.vocab_size}
  파라미터 수: {total_params:,}

학습 설정:
  데이터: TinyStories {train_config.num_stories}개
  에폭: {train_config.num_epochs}
  배치 크기: {train_config.batch_size}
  최종 Loss: {losses[-1]:.4f}
  소요 시간: {total_time:.1f}초

핵심 학습 내용:
  1. 토크나이저가 텍스트를 토큰 ID로 변환
  2. 임베딩이 토큰 ID를 벡터로 변환
  3. Self-Attention이 각 토큰 간의 관계를 학습
  4. Multi-Head Attention이 다양한 관점으로 문맥 파악
  5. Transformer Block이 정보를 처리하고 변환
  6. GPT 모델이 다음 토큰을 예측하도록 학습
  7. 학습된 모델로 자연스러운 텍스트 생성!
""")


# =============================================================================
# 5. 학습 Loss 시각화
# =============================================================================

def plot_training_loss(losses):
    """학습 과정의 loss 변화를 그래프로 시각화합니다."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 전체 loss
    axes[0].plot(losses, alpha=0.3, color="blue", label="Step Loss")
    # 이동 평균 (부드러운 곡선)
    window = min(50, len(losses) // 4) if len(losses) > 10 else 1
    if window > 1:
        smoothed = [sum(losses[max(0,i-window):i+1]) / len(losses[max(0,i-window):i+1])
                    for i in range(len(losses))]
        axes[0].plot(smoothed, color="red", linewidth=2, label=f"Moving Avg ({window})")
    axes[0].set_xlabel("Step", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training Loss", fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss 히스토그램 (처음 vs 마지막)
    split = len(losses) // 2
    if split > 0:
        axes[1].hist(losses[:split], bins=30, alpha=0.5, label="First Half", color="red")
        axes[1].hist(losses[split:], bins=30, alpha=0.5, label="Second Half", color="blue")
        axes[1].set_xlabel("Loss", fontsize=12)
        axes[1].set_ylabel("Count", fontsize=12)
        axes[1].set_title("Loss Distribution: First Half vs Second Half", fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    filename = "07_training_loss.png"
    plt.savefig(filename, dpi=100, bbox_inches="tight")
    print(f"\n✅ 학습 Loss 그래프가 '{filename}'에 저장되었습니다.")
    plt.close()


# =============================================================================
# 메인
# =============================================================================

if __name__ == "__main__":
    print("🚀 Step 7: 학습 & 텍스트 생성\n")
    train()
