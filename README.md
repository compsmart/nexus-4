# Nexus-4

Memory-native meta-routing agent with dual-stream memory, entropy-gated routing, and dynamic-depth chain-of-memory reasoning. 4th generation Nexus agent — breaks fixed-hop, soft-gating, and entity-only retrieval ceilings from Nexus-2/3.

## Architecture

Nexus-4 combines five core components:

1. **Frozen Encoder** — `all-MiniLM-L6-v2` (384d, L2-normalized). Inference-only, no training.
2. **Dual-Stream Memory** — Commitment Store (typed hard-slot with PTC tags, 10k capacity) + Contextual Pyramid (3-tier latent storage: 100/500/2000 slots with auto-promotion).
3. **Entropy-Gated Routing** — Shannon entropy of retrieval scores drives routing decisions (INJECT_FULL / INJECT_TOP1 / HEDGE / SKIP / REJECT). Adaptive retrieval width (k=3→10).
4. **Chain-of-Memory Reasoner** — Two strategies: PTC chain traversal (deterministic, no LLM) for structured queries, and semantic multi-hop with LLM bridge extraction (up to 7 hops) for natural language.
5. **LLM Generation** — Qwen2.5-7B-Instruct, 4-bit NF4 quantized, greedy decoding (temp < 0.15).

```
User Query → FrozenEncoder → Entity-Aware Retrieval → Chain-of-Memory Reasoner
  → Entropy Gate → Routing Decision → LLM Generation → Response
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full technical deep dive.

## Benchmark Results

### Synthetic Benchmark — 0.868 overall

| Suite | Score | Weight | Description |
|-------|-------|--------|-------------|
| memory_recall | 1.0 | 0.20 | Store and recall individual facts |
| multihop | 1.0 | 0.30 | Chain traversal ("following KNOWS links N times") |
| scalability | 1.0 | 0.15 | 10 to 500 entities, correct retrieval |
| learning_transfer | 0.33 | 0.15 | Rules, corrections, updates |
| composite | 0.84 | 0.20 | Mixed scenarios (reasoning, ciphers, etc.) |

### Real-World Benchmark — 0.916 overall

| Suite | Score | Weight | Description |
|-------|-------|--------|-------------|
| hotpotqa | 0.72 | 0.30 | Wikipedia multi-hop QA (bridge: 0.71, comparison: 0.78) |
| wiki_recall | 1.0 | 0.15 | Recall facts from real Wikipedia articles |
| conversation_memory | 1.0 | 0.20 | Multi-turn conversation retention |
| noise_robustness | 1.0 | 0.15 | Signal extraction from 15+ distractors |
| real_multihop | 1.0 | 0.20 | Natural-language multi-hop reasoning (2-hop, 3-hop) |

**Latency**: p50 ~1.2s, p95 ~3.7s (HotpotQA suite, GPU).

### Nexus Family Comparison

| Agent | Synthetic | Real-World | Key Approach |
|-------|-----------|------------|--------------|
| Nexus-2 | 0.982 | — | Trainable neural memory + fixed N-hop |
| Nexus-3 | 0.847 | — | Inference-only narrative + bridge-guided retrieval |
| **Nexus-4** | **0.868** | **0.916** | Dual-stream memory + dynamic reasoning depth |

## Key Innovations

- **Subject-aware dedup** (threshold 0.98): prevents merging semantically similar but factually distinct entities (e.g. "Entity_0176 LIKES red" vs "Entity_0131 LIKES red") — +35pp scalability over Nexus-3.
- **Per-hop projection layers** (7 independent `Linear(384, 384)`): prevents representation collapse at depth ≥3 (L-036).
- **PTC-tagged slots**: 14 regex patterns extract structured predicates (KNOWS, LIKES, OWNS, etc.) for deterministic chain traversal without LLM calls.
- **Narrative accumulation** (D-316): `"A KNOWS B. Furthermore, B KNOWS C."` gives +33pp EM over entity lists.
- **Entropy-based stop signal**: low entropy (< 0.3) = confident, stop reasoning; high entropy (> 1.5) = uncertain, widen retrieval.

## Project Structure

```
nexus-4/
├── nexus4/
│   ├── config.py                 # Hyperparameters with anti-pattern guards
│   ├── agent.py                  # Orchestrator: interact() loop
│   ├── memory/
│   │   ├── encoder.py            # Frozen MiniLM-L6-v2 (384d)
│   │   ├── commitment_store.py   # Hard-slot typed memory with PTC tags
│   │   ├── contextual_pyramid.py # 3-tier latent storage
│   │   └── dual_stream.py        # Routes across both memory streams
│   ├── routing/
│   │   ├── entropy_gate.py       # Shannon entropy → routing decisions
│   │   └── meta_router.py        # Per-hop projections
│   ├── reasoning/
│   │   ├── chain_of_memory.py    # PTC chains OR semantic+LLM bridges
│   │   └── bridge_extractor.py   # LLM entity extraction for hop transitions
│   └── generation/
│       └── llm_engine.py         # Qwen2.5-7B-Instruct, 4-bit, greedy
├── benchmarks/
│   ├── adapter.py                # reset/teach/query interface
│   └── real_world_suite.py       # HotpotQA, Wiki, Conv, Noise, MultiHop
├── finetune/
│   └── train_lora.py             # LoRA fine-tuning script
├── tests/
│   └── test_memory.py            # Unit tests
├── run_benchmark.py              # Benchmark entry point
├── ARCHITECTURE.md               # Full technical analysis
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Requires CUDA 12+ GPU. The 4-bit quantized Qwen2.5-7B-Instruct uses ~5GB VRAM.

## Usage

```python
from nexus4.agent import Nexus4Agent
from nexus4.config import Nexus4Config

agent = Nexus4Agent(Nexus4Config())

# Teach facts
agent.interact("My name is Alice and I work at Anthropic.")

# Query
response = agent.interact("Where do I work?")
# → "You work at Anthropic."

# Multi-hop chain
agent.interact("Alpha KNOWS Beta")
agent.interact("Beta KNOWS Charlie")
response = agent.interact("Starting from Alpha, following KNOWS links 2 times, who do you reach?")
# → "Charlie"
```

## Running Benchmarks

```bash
# Standard run
python run_benchmark.py

# Smoke test (fast)
python run_benchmark.py --profile smoke

# Single suite
python run_benchmark.py --suites memory_recall

# Real-world suite
python -m benchmarks.real_world_suite
```

## Known Limitations

- **HotpotQA bridge questions** (0.71): frozen encoder struggles to discriminate semantically similar Wikipedia paragraphs; bridge extraction with Qwen-7B-4bit succeeds ~70% of the time.
- **Learning transfer** (0.33 on synthetic): rule application and correction handling need improvement.
- **PTC extraction** is a no-op for unstructured natural language text — only matches 14 structured predicate patterns.
- **Meta router** per-hop projections are underutilized; chain-of-memory reasoner handles most routing in practice.

## Research Context

Nexus-4 is part of the [AI Research Lab](https://github.com/compsmart/agent-lab) — a research platform exploring memory-augmented AI agents. Key research findings informing the design:

| Finding | Insight |
|---------|---------|
| D-108/D-109 | Memory attention gaps 15x larger than output softmax — use entropy routing |
| D-316 | Narrative accumulation +33pp over entity lists |
| D-329 | K=3 reasoning ceiling is architecture-intrinsic — need dynamic depth |
| D-377 | Subject-aware dedup prevents entity confusion at high k |
| D-422 | Entity-name-only retrieval loses 15.8pp at hop-2 |
| L-036 | Shared per-hop projections collapse at N≥3 |
| L-347 | Two-step tokenization required for Qwen chat templates |
| L-362 | Soft memory routing plateaus at 1/n accuracy |
