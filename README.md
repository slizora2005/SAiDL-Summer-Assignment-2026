# Transformer Attention Variants & Parameter-Efficient Fine-Tuning

A from-scratch study of transformer design choices and parameter-efficient fine-tuning (PEFT), done as the **SAiDL** (Society for Artificial Intelligence and Deep Learning, BITS Goa) summer assignment. The full write-up is in [`report_final.pdf`](report_final.pdf).

**Core ML.** A small decoder-only language model on WikiText-2 with swappable components:
- **Attention:** standard multi-head (MHA), multi-query (MQA), grouped-query (GQA), linear (ELU+1) and sliding-window
- **Positional encodings:** sinusoidal, RoPE, ALiBi and relative, including length extrapolation
- **Hybrid:** a convolution + attention model with sliding-window attention and ALiBi

**PEFT.** LoRA, AdaLoRA and SoRA (sparse low-rank adaptation) on DeBERTa-v3-base for CoLA, a proximal-gradient vs. SGD-L1 comparison for SoRA's sparsity gates, and LoRA vs. SoRA on Mamba-130m.

## Highlights

- **ALiBi** gave the best in-distribution perplexity (214.35 vs. 231.15 for RoPE) and stayed flat when evaluated at 4× the training length (238.89 → 236.64), while RoPE degraded to 305.74.
- **On DeBERTa-v3, LoRA, AdaLoRA and SoRA are effectively tied** on CoLA (0.631–0.636 MCC, within seed variance) while training about 0.3–0.9M parameters.
- **On Mamba-130m, SoRA beat LoRA** on CoLA (0.519 vs. 0.385 MCC) with the same ~1.1% of parameters trained.
- **Proximal soft-thresholding is what makes SoRA sparse:** on a planted rank-3 LASSO problem it zeroed 5 of 8 gates and recovered rank 3; plain SGD with an L1 penalty zeroed none.

## Repository structure

```
.
├── core_ml/
│   ├── train.py                     # language-model training (all Core ML runs)
│   ├── eval_extrap.py               # length-extrapolation evaluation
│   ├── SAiDL_CoreML_Final.ipynb     # notebook with every run
│   └── metrics/
│       ├── attention_variants/      # per-run .jsonl logs
│       ├── positional_encoding/
│       └── conv_hybrid/
├── peft/
│   ├── SAiDL_PEFT_part1.ipynb       # LoRA / AdaLoRA / SoRA on CoLA
│   ├── SAiDL_PEFT_part2.ipynb       # proximal vs. SGD-L1 (synthetic LASSO)
│   └── SAiDL_PEFT_part3.ipynb       # LoRA vs. SoRA on Mamba-130m
├── report_final.pdf
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/slizora2005/transformer-attention-peft.git
cd transformer-attention-peft
pip install -r requirements.txt
```

## Usage

Core ML runs are launched from `core_ml/`. `train.py`'s defaults differ from the reported runs (`max_steps 5000`, `grad_accum 4`), so keep the flags below explicit. Use `--batch_size 4` at `--seq_len 2048`.

```bash
cd core_ml

# Baseline (context length 1024 is the default)
python train.py --run_name baseline --attention_type standard --pos_encoding_type sinusoidal \
  --batch_size 8 --grad_accum_steps 1 --max_steps 3000 --eval_interval 300 --eval_iters 5

# Attention variant at another context length (sliding_window | mqa | linear | gqa)
python train.py --run_name mqa_512 --attention_type mqa --seq_len 512 \
  --batch_size 8 --grad_accum_steps 1 --max_steps 3000 --eval_interval 300 --eval_iters 5

# Positional encoding (rope | alibi | relative), trained at 512
python train.py --run_name alibi_512 --pos_encoding_type alibi --seq_len 512 \
  --batch_size 8 --grad_accum_steps 1 --max_steps 3000 --eval_interval 300 --eval_iters 5

# Length extrapolation over every checkpoint in ./checkpoints
python eval_extrap.py --checkpoint_dir checkpoints --eval_lens 512 1024 2048

# Conv + attention hybrid
python train.py --run_name alibi_sliding_1024 --attention_type sliding_window --pos_encoding_type alibi \
  --window_size 256 --conv_arch interleaved --seq_len 1024 \
  --batch_size 8 --grad_accum_steps 1 --max_steps 3000 --eval_interval 300 --eval_iters 5
```

PEFT and Mamba experiments run from the three notebooks in `peft/`.

## Results

All numbers are from a **single seed** at small scale, so treat small gaps as noise. Perplexities are the best validation perplexity across evaluation checkpoints (from the report), not the last logged value.

### Core ML setup

WikiText-2 with GPT-2 BPE (50,257-token vocab). Decoder-only causal transformer: 4 layers, d_model 256, 8 heads, d_ff 1024, pre-LayerNorm. AdamW (lr 3e-4, weight decay 0.1), 200 warmup steps, 3,000 steps, batch size 8, evaluation every 300 steps on 5 batches. The baseline has 28.94M parameters.

### 1. Attention variants

Best validation perplexity (lower is better), with peak VRAM and throughput.

| Attention | Context 512 | Context 1024 | Context 2048 |
|---|---|---|---|
| Standard MHA (baseline) | – | **240.29** · 9,665 MB · 15,885 tok/s | – |
| MQA | **253.30** · 4,428 MB · 18,546 tok/s | 259.43 · 9,659 MB · 16,220 tok/s | **254.60** · 11,976 MB · 12,292 tok/s |
| Linear (ELU+1) | 295.21 · 4,466 MB · 17,922 tok/s | 249.46 · 9,730 MB · 15,323 tok/s | 287.96 · 12,047 MB · 11,449 tok/s |
| Sliding window (w = 256) | 274.02 · 4,433 MB · 18,384 tok/s | 245.75 · 9,665 MB · 16,195 tok/s | *re-run pending* |

Linear and sliding-window attention are implemented with masks here, so neither saves memory at this scale. GQA is implemented (`--attention_type gqa`) but was not part of the reported runs.

### 2. Positional encodings

Trained at context length 512.

| Encoding | Best val. PPL (in-distribution) |
|---|---|
| ALiBi | **214.35** |
| RoPE | 231.15 |
| Relative | 321.87 |

Length extrapolation (final checkpoint, evaluated at 1×, 2× and 4× the training length):

| Encoding | Eval @ 512 | @ 1024 | @ 2048 |
|---|---|---|---|
| ALiBi | 238.89 | **237.09** | **236.64** |
| RoPE (with position interpolation 0.5, 0.25) | **233.74** | 255.86 | 305.74 |
| Relative | 322.74 | 326.16 | 334.10 |

### 3. Conv + attention hybrid

Sliding-window attention (w = 256) with ALiBi plus convolution layers. The convolution layout is believed to be interleaved (inferred from the parameter count) and is still being confirmed.

| Context | Best val. PPL | Peak VRAM | Throughput |
|---|---|---|---|
| 512 | 242.58 | 4,433 MB | 18,742 tok/s |
| 1024 | 234.35 | 9,663 MB | 16,127 tok/s |
| 2048 | 240.29 | 6,286 MB | 11,869 tok/s |

### 4. PEFT on DeBERTa-v3-base (CoLA)

3 epochs, batch size 32. Metric: Matthews correlation (MCC) on the CoLA dev set.

| Method | Best dev MCC | Trainable params | Effective rank | Train time |
|---|---|---|---|---|
| LoRA (r = 8, α = 16, q/v) | 0.6308 | 296,450 | 192 | 101 s |
| AdaLoRA | **0.6360** | 296,450 | 187 / 192 | 83 s |
| SoRA | 0.6311 | 887,234 | 192 | 282 s |

The 0.005 MCC spread is within seed variance, so the three methods are effectively tied here.

### 5. Proximal update vs. SGD-L1 (synthetic LASSO)

Planted rank 3, adapter rank r = 8.

| Gate update | Exact-zero gates | Recovered rank |
|---|---|---|
| Proximal soft-threshold (SoRA) | 5 / 8 | 3 ✓ |
| SGD with L1 penalty | 0 / 8 (gates ≈ 1e-3) | – |

### 6. LoRA vs. SoRA on Mamba-130m (CoLA)

`state-spaces/mamba-130m-hf`, 2 epochs, batch size 16. Adapters on `in_proj`, `out_proj` and `x_proj` (72 modules), r = 8, α = 16, about 1.14% of parameters trained.

| Method | Dev MCC | Trainable params | Effective rank | Train time |
|---|---|---|---|---|
| LoRA | 0.3847 | 1,492,994 | – | 867 s |
| SoRA | **0.5191** | 1,493,570 | 576 | 855 s |

## Limitations

- Single seed and small models, so differences of a few perplexity points or ~0.01 MCC may not hold up.
- Linear and sliding-window attention are mask-based, so they show no memory or speed benefit at this scale.
- The sliding-window run at context 2048 needs to be re-run.
- The convolution layout of the hybrid model is still being confirmed.

## References

- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA), 2019
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*, 2023
- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, 2020
- Beltagy et al., *Longformer: The Long-Document Transformer* (sliding-window attention), 2020
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021
- Press et al., *Train Short, Test Long: Attention with Linear Biases (ALiBi)*, 2022
- Shaw et al., *Self-Attention with Relative Position Representations*, 2018
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
- Zhang et al., *AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning*, 2023
- Ding et al., *Sparse Low-rank Adaptation of Pre-trained Language Models* (SoRA), 2023
- He et al., *DeBERTaV3*, 2021
- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023

## Author

**Joel Thomas Thomas**, B.E. (Hons.) Mathematics & Computing, BITS Pilani Goa · [GitHub](https://github.com/slizora2005)
