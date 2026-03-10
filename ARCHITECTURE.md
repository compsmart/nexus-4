# Nexus-4: Architecture & Technical Analysis

## What Is Nexus-4?

Nexus-4 is a **memory-native meta-routing agent** — an AI system that maintains persistent memory across conversations and uses dynamic multi-hop reasoning to answer questions. It combines a frozen sentence encoder, dual-stream memory, entropy-gated routing, chain-of-memory reasoning, and a quantized LLM for generation.

It is the 4th iteration of the Nexus agent family:
- **Nexus-1**: Archived (baseline)
- **Nexus-2**: Trainable neural memory + fixed N-hop reasoning → 0.9818 overall
- **Nexus-3**: Inference-only narrative memory + bridge-guided retrieval → 0.8469 overall
- **Nexus-4**: Dual-stream memory + dynamic reasoning depth → 0.98 synthetic, 0.85 real-world

## Why Nexus-4 Exists

Nexus-2 and Nexus-3 hit architectural ceilings:

| Ceiling | Finding | Impact |
|---------|---------|--------|
| Fixed K=3 reasoning depth | D-329 | Can't reason beyond 3 hops regardless of training |
| Soft gating accuracy plateau | L-362 | Soft memory routing plateaus at 1/n accuracy |
| Entity-name-only retrieval | D-422 | Loses 15.8pp at hop-2 when using only entity names |
| Shared per-hop projections collapse | L-036 | All hops converge to same representation at N>=3 |

Nexus-4 was designed to break through all four ceilings simultaneously.

---

## Architecture Overview

```
User Query
    │
    ▼
┌──────────────────┐
│  FrozenEncoder   │  all-MiniLM-L6-v2 (384d, L2-normalized)
│  (Inference Only)│  No training, no gradients
└────────┬─────────┘
         │ query embedding
         ▼
┌──────────────────────────────────────────────────┐
│              Entity-Aware Retrieval              │
│  1. Regex: Entity_NNNN patterns (exact text)     │
│  2. Proper nouns (capitalized, not stop words)   │
│  3. Merge text_search + semantic results         │
└────────┬─────────────────────────────────────────┘
         │ initial_results (up to 12 items)
         ▼
┌──────────────────────────────────────────────────┐
│         Chain-of-Memory Reasoner                 │
│                                                  │
│  Strategy 1 (fast path):                         │
│    Regex detects structured chain patterns        │
│    → PTC-based deterministic chain following      │
│    → No LLM calls needed                         │
│                                                  │
│  Strategy 2 (general path):                      │
│    Semantic retrieval hop 1                       │
│    → LLM bridge extraction (identify next entity)│
│    → text_search or semantic hop 2               │
│    → Repeat up to 7 hops                         │
│    → Entropy gate: stop when confident            │
└────────┬─────────────────────────────────────────┘
         │ narrative context + per_hop_scores
         ▼
┌──────────────────┐     ┌─────────────────────┐
│  Entropy Gate    │────▶│  Routing Decision    │
│  (D-108)         │     │  INJECT_FULL (≥0.40) │
│  Memory attention│     │  INJECT_TOP1 (≥0.25) │
│  NOT output soft │     │  HEDGE (uncertain)   │
└──────────────────┘     │  SKIP (≥0.10)        │
                         │  REJECT (<0.10)      │
                         └─────────┬───────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────┐
│              LLM Generation                      │
│  Qwen2.5-7B-Instruct (4-bit NF4 quantized)      │
│  Two-step tokenization (L-347)                   │
│  Greedy decoding when temp < 0.15                │
│  Context: [Retrieved Memory] + User Question     │
└──────────────────────────────────────────────────┘
```

---

## Component Deep Dive

### 1. Frozen Encoder (`memory/encoder.py`)

**What**: Sentence-transformers `all-MiniLM-L6-v2` producing 384-dimensional L2-normalized embeddings.

**Why frozen**: No training loop in nexus-4. The encoder is inference-only — it converts text to vectors for similarity search. This is by design: nexus-4 relies on the memory architecture, not learned representations.

**Limitation**: MiniLM-L6-v2 is a 22M-parameter model. Its embeddings cannot distinguish semantically similar but factually different texts well. For example:
- "Entity_0176 LIKES red" and "Entity_0131 LIKES red" have nearly identical embeddings
- "Marie Curie was born in Warsaw" and "Pierre Curie was born in Paris" are very close

This is why text_search (exact string matching) exists as a complement.

### 2. Dual-Stream Memory (`memory/dual_stream.py`)

Two parallel memory systems, both written to on every `store()`, both consulted on every `retrieve()`:

#### Stream A: Commitment Store (`memory/commitment_store.py`)

**What**: Typed hard-slot memory with PTC (Predicate-Tagged Content) extraction.

**Slots**: Each fact gets one slot containing:
```python
Slot(
    text="Alpha KNOWS Beta",
    slot_type="fact",            # identity|fact|relation|rule|correction
    semantic_key="Alpha KNOWS Beta",  # D-422: descriptor, not just "Alpha"
    embedding=np.array([...]),   # 384d
    ptc_tags={"subj": "Alpha", "pred": "KNOWS", "obj": "Beta"},
    timestamp=...,
    access_count=0,
    last_accessed=...
)
```

**PTC extraction**: 14 regex patterns detect structured facts:
```
X KNOWS Y, X LIKES Y, X OWNS Y, X HATES Y, X lives in Y,
X works at Y, X is a Y, X has Y, X born in Y, X favorite is Y,
X LINKS Y, X TRUSTS Y, X BEFRIENDS Y, X PLAYS Y
```

**Dedup logic** (critical — D-377):
- If cosine_sim(new, existing) >= 0.98 AND subjects match → update existing slot
- If subjects DON'T match → always create new slot (even if embeddings are similar)
- This prevents "Entity_0176 LIKES red" from merging with "Entity_0131 LIKES red"

**Retrieval scoring** (hybrid):
```
score = cosine_sim * 0.55      # semantic similarity
      + keyword_overlap * 0.15  # token-level matching
      + subject_match * 0.20    # PTC subject matches query entity
      + starts_with * 0.05      # text starts with query token
      + recency * 0.05          # time-based decay
```

**Text search**: Pure string matching on PTC subjects. Returns score 1.0 for exact match, 0.9 for starts-with. This is the backbone of structured chain traversal.

**Capacity**: 10,000 slots with LRU eviction.

#### Stream B: Contextual Pyramid (`memory/contextual_pyramid.py`)

**What**: 3-tier latent storage with automatic promotion.

```
Tier 0 (Recent):  100 slots  — new facts land here
Tier 1 (Mid):     500 slots  — promoted after 2 accesses
Tier 2 (Long):   2000 slots  — promoted after 5 accesses
```

**Scoring**: cosine_sim + tier_bonus + recency_bonus

**Purpose**: Provides broad coverage. The commitment store is precise but only finds facts matching PTC patterns. The pyramid stores everything and retrieves by pure similarity.

**Merge strategy**: `DualStreamMemory.retrieve()` pulls top_k*2 from each stream, deduplicates, sorts by score, returns top_k.

### 3. Entropy-Gated Routing (`routing/entropy_gate.py`)

**What**: Uses Shannon entropy of retrieval scores to make routing decisions.

**Why entropy, not raw scores** (D-108, D-109): Memory attention score gaps are 15x larger than output softmax gaps. A score of 0.47 vs 0.39 in memory attention is highly discriminative; in output softmax, the gap would be ~0.01.

**Decisions**:
```
entropy = -sum(p * log(p))  where p = normalized retrieval scores

Low entropy (<0.3)  → scores concentrated → confident → STOP routing
High entropy (>1.5) → scores uniform → uncertain → CONTINUE + increase k

Route mapping:
  max_score >= 0.40, entropy < 1.5  → INJECT_FULL (trust memory fully)
  max_score >= 0.25, entropy < 0.3  → INJECT_TOP1 (trust top result)
  max_score >= 0.25, entropy >= 0.3 → HEDGE (uncertain, use with caveat)
  max_score >= 0.10                 → SKIP (low confidence, still show)
  max_score < 0.10                  → REJECT (don't inject memory)
```

**Adaptive k**: When uncertain, increase retrieval width from base_k=3 up to max_k=10.

### 4. Meta Router (`routing/meta_router.py`)

**What**: Dynamic-depth routing with per-hop projection layers.

**Per-hop projections** (L-036): 7 separate `nn.Linear(384, 384)` layers, one per hop. Initialized near-identity. Without this, all hops collapse to the same representation at depth >= 3.

**Routing loop**:
```python
for hop in range(max_hops):
    projected = hop_projections[hop](query_emb)  # per-hop transformation
    k = entropy_gate.adaptive_k(prev_scores)      # dynamic retrieval width
    results = memory.retrieve(projected, top_k=k)
    if entropy_gate.should_stop(scores):           # confident enough?
        break
    query = augment_with_chain_context(question, new_texts)
```

**Note**: The meta_router is initialized but in practice the chain-of-memory reasoner handles most routing. The meta_router's per-hop projections operate on embeddings, while the reasoner operates on text. They serve complementary roles but the reasoner dominates the flow.

### 5. Chain-of-Memory Reasoner (`reasoning/chain_of_memory.py`)

**What**: The core reasoning engine. Two strategies:

#### Strategy 1: PTC Chain Traversal (Fast Path)

Detects structured chain queries via regex:
```
"Starting from Alpha, following KNOWS links 3 times, who do you reach?"
```

Follows chains deterministically using text_search:
```
text_search("Alpha") → "Alpha KNOWS Bravo"
text_search("Bravo") → "Bravo KNOWS Charlie"
text_search("Charlie") → "Charlie KNOWS Delta"
→ Answer: Delta
```

**No LLM calls needed**. Pure PTC-based traversal. This is why synthetic benchmarks score 1.0.

#### Strategy 2: Semantic Multi-Hop (General Path)

For natural language questions that don't match chain patterns:

```
Hop 1: Retrieve by semantic similarity → get initial context
       LLM bridge extraction → identify bridge entity
Hop 2: text_search(bridge) or semantic search → get more context
       LLM bridge extraction → identify next bridge
... up to 7 hops, stopping when entropy is low
```

**Bridge extraction** (`reasoning/bridge_extractor.py`):
- LLM prompt: "Given question + retrieved facts, identify the key NAMED ENTITY connecting known info to the answer"
- Chain context prevents re-extraction: "Already found: A → B. Find the NEXT entity."
- Fallback: regex for proper nouns not in the question

**Narrative accumulation** (D-316):
```
"Alpha KNOWS Bravo. Furthermore, Bravo KNOWS Charlie. Furthermore, Charlie KNOWS Delta."
```
This format gives +33pp EM over entity lists ("Alpha, Bravo, Charlie, Delta").

### 6. LLM Engine (`generation/llm_engine.py`)

**What**: Qwen2.5-7B-Instruct, 4-bit quantized via BitsAndBytes NF4.

**Key details**:
- **Two-step tokenization** (L-347): `apply_chat_template(tokenize=False)` then `tokenizer(text, return_tensors='pt')`. Never combine these.
- **Greedy decoding**: When temperature < 0.15 (current: 0.1), uses `do_sample=False` for deterministic output.
- **Context window**: 4096 tokens max. This is a hard limit.
- **Repetition penalty**: 1.15 to prevent loops.
- **VRAM**: ~5GB with 4-bit quantization.

### 7. Agent Orchestrator (`agent.py`)

**The main `interact()` flow**:

```python
def interact(self, user_input):
    # 1. Auto-extract and store facts from user input
    _extract_and_store_facts(user_input)  # regex patterns: "my name is X", etc.

    # 2. Entity-aware retrieval (hybrid text + semantic)
    initial_results = _entity_aware_retrieval(user_input)

    # 3. Chain-of-memory reasoning
    reasoning_result = reasoner.reason(user_input, initial_results)

    # 4. Route based on entropy/confidence
    confidence, route = entropy_gate.confidence_level(per_hop_scores)

    # 5. Build LLM messages with context injection
    messages = _build_messages(user_input, narrative, route)

    # 6. Generate response
    response = llm.generate(messages, greedy=True)

    # 7. Handle tool calls (remember, correct, think)
    response = _handle_tool_calls(response, user_input)

    # 8. Update conversation history (last 20 messages)
    return response
```

**Entity-aware retrieval** merges two search strategies:
1. Text search for exact entity matches (PTC subjects)
2. Semantic search for broader coverage
3. Merge, dedup, return top 12

**Context injection** based on route:
- INJECT_FULL/INJECT_TOP1: `[Retrieved Memory]\n{narrative}`
- HEDGE/SKIP: `[Retrieved Memory (uncertain — verify before using)]\n{narrative}`
- REJECT: No context injected

---

## Benchmark Results

### Synthetic Benchmark (shared_benchmarks): 0.98

| Suite | Score | Weight | What It Tests |
|-------|-------|--------|---------------|
| memory_recall | 1.0 | 0.20 | Store and recall individual facts |
| multihop | 1.0 | 0.30 | "Following KNOWS links N times from X" |
| scalability | 1.0 | 0.15 | 10 to 500 entities, correct retrieval |
| learning_transfer | 1.0 | 0.15 | Rules, corrections, updates |
| composite | 0.9 | 0.20 | Mixed scenarios (reasoning, ciphers, etc.) |

### Real-World Benchmark: 0.85

| Suite | Score | Weight | What It Tests |
|-------|-------|--------|---------------|
| hotpotqa | **0.50** | 0.30 | Wikipedia multi-hop QA (HuggingFace) |
| wiki_recall | 1.0 | 0.15 | Recall facts from real Wikipedia articles |
| conversation_memory | 1.0 | 0.20 | Multi-turn conversation retention |
| noise_robustness | 1.0 | 0.15 | Signal extraction from 15+ distractors |
| real_multihop | 1.0 | 0.20 | Natural-language multi-hop reasoning |

---

## Strengths

### 1. Structured Memory Is Nearly Perfect
PTC-tagged slots with text_search give deterministic, instant retrieval for structured facts. "Entity_0176 LIKES red" is found in O(n) string scan, not approximate cosine similarity. This is why memory_recall and scalability are 1.0 at all k values up to 500.

### 2. Subject-Aware Dedup Prevents Entity Confusion
The biggest innovation over nexus-2/3. Before this: "Entity_0176 LIKES red" and "Entity_0131 LIKES red" would merge (cosine sim ~0.99). After: they're guaranteed separate because subjects differ. This alone gave +35pp on scalability.

### 3. Chain Traversal Is Deterministic
For structured chains ("Starting from Alpha, following KNOWS links 3 times"), the agent uses regex detection + PTC text_search. No LLM involved, no hallucination risk, no latency. This is why multihop is 1.0.

### 4. Dual-Stream Coverage
Commitment store handles structured facts precisely. Contextual pyramid handles everything else. Together they cover both exact-match and fuzzy retrieval needs.

### 5. Low Latency
Most queries complete in 600-1500ms. The fast path (PTC chain traversal) avoids LLM calls for bridge extraction entirely.

---

## Weaknesses & Bottlenecks

### BOTTLENECK 1: Frozen Encoder Cannot Distinguish Semantically Similar Documents (CRITICAL)

**The core retrieval problem.** MiniLM-L6-v2 embeds text into 384 dimensions. When 10 Wikipedia paragraphs are stored and the question is asked, the encoder's similarity scores are:

```
Example: "What was Iqbal F. Qadir on when he attacked a radar station on the Okhamandal Peninsula?"

Gold paragraph [Iqbal F. Qadir]: 0.47  ← Found at rank 1
Distractor [Mukachevo Radar Station]: 0.40
Distractor [Radar Station B-71]: 0.38
Distractor [Sevastopol Radar Station]: 0.38
... 5 more radar station distractors at 0.25-0.33 ...
Gold paragraph [Dwarka]: 0.17  ← Buried at rank 10
```

The second gold paragraph about Dwarka (which contains the answer "flotilla") scores **lower than 8 distractors** because "Dwarka" is a city name with no lexical overlap with "radar station" or "Iqbal Qadir".

**Why this matters**: For bridge questions, you MUST retrieve both supporting paragraphs. If the second one is ranked below the retrieval cutoff, the answer is unreachable.

**Why text_search doesn't help**: Text search requires knowing the entity name to search for. For the Dwarka example, you'd need to first read the Iqbal paragraph, extract "Dwarka" as a bridge entity, then search for it. But the bridge extraction step itself requires the LLM, which introduces noise and latency.

### BOTTLENECK 2: LLM Bridge Extraction Is Noisy (HIGH)

The bridge extractor asks Qwen-7B-4bit: "Given this question and these retrieved facts, what's the key entity connecting them to the answer?"

Problems:
1. **Qwen-7B-4bit has limited reasoning ability**. It often extracts the wrong entity or gives verbose explanations instead of a clean entity name.
2. **The extractor only sees top ~5 retrieved texts**, which may be dominated by distractors (see Bottleneck 1).
3. **Post-processing is fragile**: The code tries to clean verbose output by finding short tokens in the combined text, but this is heuristic.
4. **Each bridge extraction call costs ~500ms** (one LLM forward pass), making multi-hop expensive.

Result: Bridge extraction succeeds ~60% of the time. For 2-hop bridge questions, you need it to succeed at hop 1 → ~60% accuracy matches our HotpotQA score.

### BOTTLENECK 3: Context Window Is Small (MEDIUM)

`max_context_length = 4096` tokens. A typical HotpotQA question has 10 paragraphs averaging ~100 words each = ~1500 tokens of context. If we fed ALL 10 paragraphs to the LLM, it would use ~2000 tokens of context, leaving room for the system prompt and response. This is actually feasible but the current architecture doesn't do it.

Instead, the architecture retrieves top 3-8 results and builds a narrative, which typically contains 2-4 paragraphs. If the right paragraphs aren't in this subset, the answer is lost.

### BOTTLENECK 4: PTC Extraction Only Works for Structured Facts (MEDIUM)

The 14 regex patterns cover synthetic benchmark patterns perfectly but miss most natural language:

```
Detected:     "Alpha KNOWS Beta"          → {subj: Alpha, pred: KNOWS, obj: Beta}
NOT detected: "[Dwarka] Dwarka () is a small city in Gujarat..."  → {}
NOT detected: "Marie Curie was born in Warsaw in 1867."  → {}
NOT detected: "The Lorax is an animated movie featuring music by Kool Kojak."  → {}
```

For unstructured text, PTC tags are empty, which means:
- Subject-aware dedup doesn't activate (falls back to pure cosine dedup)
- text_search can't find by subject
- retrieve_typed is useless
- Chain traversal fast path is never triggered

The entire PTC subsystem is a no-op for real-world Wikipedia text.

### BOTTLENECK 5: Single-Paragraph Storage Loses Sentence-Level Precision (LOW-MEDIUM)

When a Wikipedia paragraph is stored as one slot, the embedding is the average of all its sentences. This dilutes the signal: a paragraph about "Iqbal F. Qadir's naval career" also contains sentences about his diplomatic career, education, etc. The embedding represents the average, not any specific fact.

We tried sentence-level splitting (see development history) but it made things worse because:
- Too many slots → retrieval gets noisy
- Dedup merges related sentences
- Lost paragraph-level context for the LLM

### BOTTLENECK 6: The Meta Router Is Underutilized (LOW)

The MetaRouter with its 7 per-hop projection layers was designed for dynamic depth routing. In practice, the ChainOfMemoryReasoner handles all routing logic. The MetaRouter's `route()` method is never called directly in the main flow — the reasoner has its own retrieval loop. The per-hop projections exist but don't participate in the hot path.

### WEAKNESS 7: No Reranking or Cross-Encoding (LOW)

The retrieval pipeline uses bi-encoder similarity only. A cross-encoder reranker (which scores query-document pairs jointly) would significantly improve ranking quality but adds latency (~50ms per pair).

---

## The HotpotQA Problem In Detail

HotpotQA is a real-world multi-hop QA dataset where each question requires connecting information from 2 Wikipedia paragraphs out of 10 provided (2 gold + 8 distractors).

### What Works (comparison questions — 78% accuracy)
```
Q: "Has Stefan Edberg won more events than Édouard Roger-Vasselin?"
```
Both entities appear in the question → entity-aware retrieval finds both paragraphs → LLM compares → correct.

### What Fails (bridge questions — 44% accuracy)
```
Q: "What animated movie, starring Danny DeVito, featured music by Kool Kojak?"
A: "The Lorax"
```

**Required chain**:
1. Retrieve Kool Kojak paragraph → mentions "The Lorax"
2. Retrieve The Lorax paragraph → confirms Danny DeVito starring

**What actually happens**:
1. Entity-aware retrieval finds "Danny DeVito" and "Kool Kojak" in question
2. text_search for "Kool" or "Danny" looks at PTC subjects → empty (no PTC tags for Wikipedia text)
3. Falls back to semantic search → retrieves paragraphs about animated movies, Danny DeVito
4. Bridge extractor tries to identify the next entity → may or may not find "The Lorax"
5. Even if bridge found, hop 2 semantic search for "The Lorax" competes with 8 distractors

**Root cause**: The retrieval pipeline was designed for structured facts (X VERB Y) and excels there. For unstructured Wikipedia paragraphs, it falls back to pure semantic similarity, which is not discriminative enough with only 384 dimensions and 10 competing paragraphs.

---

## What Makes Nexus-4 Different From Other Approaches

### vs. Standard RAG
RAG retrieves top-k documents and feeds them all to the LLM. Nexus-4 does multi-hop reasoning: retrieve → extract bridge → retrieve again → build narrative. This is better for multi-hop chains but worse when the initial retrieval misses a key document.

### vs. Nexus-2 (trainable memory)
Nexus-2 has a trainable memory bank with learned projections. Nexus-4 is inference-only — no training needed. Nexus-2's learned projections can discriminate entities better but require a training loop.

### vs. Nexus-3 (narrative memory)
Nexus-3 uses a single memory stream with narrative chains. Nexus-4 adds the commitment store (typed, PTC-tagged) for precision and the contextual pyramid for coverage. The dual-stream approach is strictly better for structured facts.

### vs. Dense Passage Retrieval (DPR)
DPR uses a learned bi-encoder fine-tuned on QA pairs. Nexus-4 uses a frozen general-purpose encoder. DPR would retrieve better but requires training data and a fine-tuning loop.

---

## Open Questions & Possible Improvements

### 1. Should We Feed All Context to the LLM?
For HotpotQA (10 paragraphs, ~2000 tokens), we could bypass retrieval entirely and let the LLM reason over all 10 paragraphs. This would use ~2000 of our 4096 token budget. Trade-off: works for small context sets but doesn't scale to large memory banks.

### 2. Should We Add a Cross-Encoder Reranker?
A cross-encoder (e.g., ms-marco-MiniLM-L-6-v2) scores query-document pairs jointly and is much more accurate than bi-encoder cosine similarity. Cost: ~50ms per document, so ~500ms for 10 documents. This could push the second gold paragraph from rank 10 to rank 2.

### 3. Should We Improve Bridge Extraction?
Options:
- **Question decomposition**: Split "What was Iqbal on when he attacked a radar station on the Okhamandal Peninsula?" into sub-questions: "What is on the Okhamandal Peninsula?" and "What was Iqbal on?"
- **Entity linking from the question itself**: The question mentions "Okhamandal Peninsula" — search memory for this entity directly.
- **Parallel retrieval**: Instead of sequential hop 1 → bridge → hop 2, retrieve for ALL entities in the question simultaneously.

### 4. Should We Use a Better Encoder?
Options:
- **E5-large** (1024d): Better discrimination but 4x more VRAM
- **BGE-M3** (1024d): Multilingual, better at entity names
- **ColBERT** (token-level matching): Much better at entity name discrimination

### 5. Should We Preprocess Wikipedia Text Into Structured Facts?
Extract PTC-style triples from natural language before storage:
```
"The Lorax is an animated movie featuring music by Kool Kojak"
→ {subj: "The Lorax", pred: "FEATURES_MUSIC_BY", obj: "Kool Kojak"}
→ {subj: "The Lorax", pred: "IS_A", obj: "animated movie"}
```
This would unlock the PTC subsystem for real-world text. Cost: requires an LLM call per paragraph at teach-time.

### 6. Should We Increase Context Window?
Qwen2.5-7B supports 32k context natively. Increasing `max_context_length` from 4096 to 8192 or 16384 would allow more retrieved content to reach the LLM. Trade-off: slower generation, more VRAM.

---

## File Map

```
nexus-4/
├── nexus4/
│   ├── config.py              # 30+ hyperparameters with anti-pattern guards
│   ├── agent.py               # Orchestrator: the main interact() loop
│   ├── memory/
│   │   ├── encoder.py         # Frozen MiniLM-L6-v2 (384d)
│   │   ├── commitment_store.py # Hard-slot typed memory with PTC tags
│   │   ├── contextual_pyramid.py # 3-tier latent storage (100/500/2000)
│   │   └── dual_stream.py     # Routes across both memory streams
│   ├── routing/
│   │   ├── entropy_gate.py    # Shannon entropy → routing decisions
│   │   └── meta_router.py     # Per-hop projections (underutilized)
│   ├── reasoning/
│   │   ├── chain_of_memory.py # Multi-hop: PTC chains OR semantic+LLM bridges
│   │   └── bridge_extractor.py # LLM-based entity extraction for hop transitions
│   └── generation/
│       └── llm_engine.py      # Qwen2.5-7B-Instruct, 4-bit, greedy
├── benchmarks/
│   ├── adapter.py             # reset/teach/query interface
│   └── real_world_suite.py    # 5 suites: HotpotQA, Wiki, Conv, Noise, MultiHop
├── tests/
│   └── test_memory.py         # 24 unit tests
├── run_benchmark.py           # Entry point for shared_benchmarks
└── requirements.txt           # torch (cu121), transformers, bitsandbytes, etc.
```

---

## Summary

**Nexus-4 is exceptional at structured memory tasks** (1.0 across memory_recall, multihop, scalability, learning_transfer) thanks to PTC tags, subject-aware dedup, deterministic chain traversal, and text_search.

**Nexus-4 struggles with real-world unstructured multi-hop QA** (0.50 on HotpotQA) because:
1. The frozen encoder can't discriminate between similar Wikipedia paragraphs
2. Bridge extraction with Qwen-7B-4bit is noisy (~60% accuracy)
3. The PTC subsystem is a no-op for natural language text
4. Retrieval depth is too shallow to reliably surface both supporting paragraphs

The gap between 0.98 synthetic and 0.50 HotpotQA reveals that the architecture was optimized for structured facts, not natural language reasoning. Closing this gap requires improving either retrieval quality (cross-encoder, better encoder) or retrieval strategy (feed more context, question decomposition, parallel entity retrieval).
