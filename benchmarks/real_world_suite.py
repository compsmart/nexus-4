#!/usr/bin/env python3
"""Real-World Benchmark Suite for Nexus-4.

Tests the agent against real Wikipedia text, real multi-hop questions,
conversation memory, knowledge updates, and noise robustness.

Unlike the synthetic benchmark, this uses:
- HotpotQA distractor setting (real Wikipedia, real questions)
- Multi-turn conversation memory with realistic dialogue
- Contradiction/update handling
- Long-document ingestion and recall
- Noise robustness at realistic scale

Usage:
    python -m benchmarks.real_world_suite                    # Full run
    python -m benchmarks.real_world_suite --suite hotpotqa   # Single suite
    python -m benchmarks.real_world_suite --quick            # Fast subset
"""

import argparse
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class SuiteResult:
    suite_id: str
    total: int = 0
    correct: int = 0
    accuracy: float = 0.0
    details: List[Dict] = field(default_factory=list)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    breakdown: Dict[str, float] = field(default_factory=dict)


def _normalize(text: str) -> str:
    """Normalize text for comparison: lowercase, strip articles and punctuation."""
    text = text.lower().strip()
    text = re.sub(r'^(the|a|an)\s+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _contains_answer(response: str, answer: str) -> bool:
    """Check if response contains the answer.

    Uses only general-purpose matching — no hardcoded domain knowledge.
    1. Exact substring (case-insensitive)
    2. Normalized substring (strip articles/punctuation)
    3. Token overlap ≥ 80%
    """
    resp_lower = response.lower().strip()
    ans_lower = answer.lower().strip()

    # 1. Direct containment
    if ans_lower in resp_lower:
        return True

    # 2. Normalized containment
    resp_norm = _normalize(response)
    ans_norm = _normalize(answer)
    if ans_norm and ans_norm in resp_norm:
        return True

    # 3. Token overlap: ≥ 80% of answer tokens appear in response
    ans_tokens = set(ans_norm.split())
    resp_tokens = set(resp_norm.split())
    if ans_tokens and len(ans_tokens & resp_tokens) / len(ans_tokens) >= 0.8:
        return True

    return False


def _compute_latency(latencies: List[float]) -> Tuple[float, float]:
    if not latencies:
        return 0.0, 0.0
    s = sorted(latencies)
    p50 = s[len(s) // 2]
    p95 = s[int(len(s) * 0.95)]
    return p50, p95


# ---------------------------------------------------------------------------
# Suite 1: HotpotQA — Real Wikipedia Multi-Hop QA
# ---------------------------------------------------------------------------

class HotpotQASuite:
    """Real multi-hop QA from HotpotQA distractor setting.

    Each question requires reasoning over 2 Wikipedia paragraphs.
    10 paragraphs are provided (2 relevant + 8 distractors).
    The agent must ingest all paragraphs and answer the question.
    """

    def __init__(self, n_questions: int = 50, difficulty: str = "all"):
        self.n_questions = n_questions
        self.difficulty = difficulty  # "easy", "medium", "hard", "all"

    def run(self, adapter) -> SuiteResult:
        from datasets import load_dataset

        log.info("Loading HotpotQA distractor validation set...")
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

        # Filter by difficulty if requested
        if self.difficulty != "all":
            ds = ds.filter(lambda x: x["level"] == self.difficulty)

        # Sample questions deterministically
        rng = random.Random(42)
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        indices = indices[:self.n_questions]

        results = []
        latencies = []
        type_results = {}  # bridge vs comparison

        for idx in indices:
            example = ds[idx]
            question = example["question"]
            answer = example["answer"]
            q_type = example["type"]  # "bridge" or "comparison"
            context_titles = example["context"]["title"]
            context_sentences = example["context"]["sentences"]

            adapter.reset()

            # Teach all context paragraphs (2 gold + 8 distractors)
            for title, sentences in zip(context_titles, context_sentences):
                paragraph = f"[{title}] " + " ".join(sentences)
                adapter.teach(paragraph)

            # Query
            t0 = time.time()
            response = adapter.query(question)
            elapsed_ms = (time.time() - t0) * 1000
            latencies.append(elapsed_ms)

            hit = _contains_answer(response, answer)

            type_results.setdefault(q_type, []).append(hit)
            results.append({
                "question": question,
                "expected": answer,
                "response": response[:200],
                "correct": hit,
                "type": q_type,
                "level": example["level"],
                "latency_ms": elapsed_ms,
            })

        correct = sum(1 for r in results if r["correct"])
        accuracy = correct / len(results) if results else 0.0
        p50, p95 = _compute_latency(latencies)

        breakdown = {}
        for t, hits in type_results.items():
            breakdown[t] = sum(hits) / len(hits) if hits else 0.0

        return SuiteResult(
            suite_id="hotpotqa",
            total=len(results),
            correct=correct,
            accuracy=accuracy,
            details=results,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            breakdown=breakdown,
        )


# ---------------------------------------------------------------------------
# Suite 2: Wiki Article Ingestion + Recall
# ---------------------------------------------------------------------------

_WIKI_ARTICLES = [
    {
        "title": "Marie Curie",
        "paragraphs": [
            "Marie Salomea Skłodowska Curie was a Polish and naturalized-French physicist and chemist who conducted pioneering research on radioactivity.",
            "She was the first woman to win a Nobel Prize, the first person and the only woman to win the Nobel Prize twice, and the only person to win the Nobel Prize in two scientific fields: physics and chemistry.",
            "Marie Curie was born on 7 November 1867 in Warsaw, Kingdom of Poland, which was then part of the Russian Empire.",
            "Marie Curie discovered two radioactive elements: polonium, which she named after her homeland Poland, and radium.",
            "During World War I, Marie Curie developed mobile radiography units, called petites Curies, to provide X-ray services to field hospitals.",
            "Pierre Curie, her husband and fellow researcher, shared the 1903 Nobel Prize in Physics with Marie Curie and physicist Henri Becquerel.",
            "Marie Curie died on 4 July 1934 at the Sancellemoz sanatorium in Passy, Haute-Savoie, France, of aplastic anemia likely caused by long-term radiation exposure.",
        ],
        "questions": [
            ("Where and when was Marie Curie born?", ["Warsaw", "1867"]),
            ("What two elements did Marie Curie discover?", ["polonium", "radium"]),
            ("How did Marie Curie die?", ["aplastic anemia", "radiation"]),
            ("Who shared the 1903 Nobel Prize in Physics with Marie Curie?", ["Pierre Curie", "Becquerel"]),
            ("What did Marie Curie develop during World War I?", ["radiography", "X-ray"]),
            ("Why was polonium named polonium?", ["Poland", "homeland"]),
        ],
    },
    {
        "title": "Alan Turing",
        "paragraphs": [
            "Alan Mathison Turing was an English mathematician, computer scientist, logician, cryptanalyst, philosopher, and theoretical biologist.",
            "Turing was born on 23 June 1912 in Maida Vale, London. His father was Julius Mathison Turing, who served in the Indian Civil Service.",
            "Turing is widely considered to be the father of theoretical computer science and artificial intelligence.",
            "During the Second World War, Turing worked at Bletchley Park, Britain's codebreaking centre. He devised techniques for speeding the breaking of German ciphers, including the Enigma machine.",
            "Turing proposed an experiment known as the Turing test, published in 1950 in his paper 'Computing Machinery and Intelligence', as a measure of machine intelligence.",
            "In 1952, Turing was prosecuted for homosexual acts. He accepted chemical castration treatment as an alternative to prison.",
            "Turing died on 7 June 1954, 16 days before his 42nd birthday, from cyanide poisoning. An inquest determined his death as a suicide.",
            "In 2013, Queen Elizabeth II granted Turing a posthumous pardon. The Alan Turing law is now an informal term for a 2017 law that retroactively pardoned men cautioned or convicted under historical legislation that outlawed homosexual acts.",
        ],
        "questions": [
            ("Where was Alan Turing born?", ["Maida Vale", "London"]),
            ("What did Turing work on at Bletchley Park?", ["codebreaking", "Enigma"]),
            ("What is the Turing test?", ["machine intelligence", "Computing Machinery", "intelligent behavior", "measure of"]),
            ("How did Alan Turing die?", ["cyanide", "suicide"]),
            ("When was Turing granted a posthumous pardon?", ["2013"]),
        ],
    },
    {
        "title": "The Great Wall of China",
        "paragraphs": [
            "The Great Wall of China is a series of fortifications that were built across the historical northern borders of ancient Chinese states and Imperial China as protection against various nomadic groups.",
            "Several walls were built from as early as the 7th century BC, with the most well-known sections built between 220-206 BC by Qin Shi Huang, the first Emperor of China.",
            "The best-known and best-preserved section of the Great Wall was built during the Ming dynasty (1368-1644).",
            "The total length of all sections of the Great Wall ever built amounts to approximately 21,196 kilometres (13,171 miles), with the Ming dynasty walls measuring approximately 8,850 km (5,500 mi).",
            "The wall spans from Liaodong in the east to Lop Lake in the west, along an arc that roughly delineates the southern edge of Inner Mongolia.",
            "Contrary to popular belief, the Great Wall of China is not visible from space with the unaided eye.",
            "The Great Wall was designated a UNESCO World Heritage Site in 1987.",
        ],
        "questions": [
            ("How long is the Great Wall of China?", ["21,196", "13,171"]),
            ("Who built the most well-known early sections?", ["Qin Shi Huang"]),
            ("Which dynasty built the best-preserved sections?", ["Ming"]),
            ("Is the Great Wall visible from space?", ["not visible", "not"]),
            ("When was the Great Wall designated a UNESCO World Heritage Site?", ["1987"]),
        ],
    },
]


class WikiRecallSuite:
    """Test ingestion and recall of real Wikipedia articles.

    Feeds in multi-paragraph articles and asks factual questions
    that require finding specific information within the text.
    """

    def run(self, adapter) -> SuiteResult:
        results = []
        latencies = []

        for article in _WIKI_ARTICLES:
            adapter.reset()

            # Teach all paragraphs
            for para in article["paragraphs"]:
                adapter.teach(para)

            # Ask questions
            for question, answer_keywords in article["questions"]:
                t0 = time.time()
                response = adapter.query(question)
                elapsed_ms = (time.time() - t0) * 1000
                latencies.append(elapsed_ms)

                hit = any(kw.lower() in response.lower() for kw in answer_keywords)

                results.append({
                    "article": article["title"],
                    "question": question,
                    "expected_keywords": answer_keywords,
                    "response": response[:200],
                    "correct": hit,
                    "latency_ms": elapsed_ms,
                })

        correct = sum(1 for r in results if r["correct"])
        accuracy = correct / len(results) if results else 0.0
        p50, p95 = _compute_latency(latencies)

        # Breakdown by article
        breakdown = {}
        for article in _WIKI_ARTICLES:
            title = article["title"]
            article_results = [r for r in results if r["article"] == title]
            breakdown[title] = sum(1 for r in article_results if r["correct"]) / len(article_results) if article_results else 0.0

        return SuiteResult(
            suite_id="wiki_recall",
            total=len(results),
            correct=correct,
            accuracy=accuracy,
            details=results,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            breakdown=breakdown,
        )


# ---------------------------------------------------------------------------
# Suite 3: Conversation Memory — Multi-Turn Dialogue with Scattered Facts
# ---------------------------------------------------------------------------

_CONVERSATIONS = [
    {
        "id": "conv_1",
        "description": "User shares personal info across multiple turns",
        "turns": [
            {"role": "teach", "text": "My name is Sarah and I work as a software engineer at Google."},
            {"role": "teach", "text": "I have a golden retriever named Max who is 3 years old."},
            {"role": "teach", "text": "I just moved to Seattle from San Francisco last month."},
            {"role": "teach", "text": "My favorite programming language is Rust and I contribute to open source projects on weekends."},
            {"role": "teach", "text": "I graduated from MIT with a degree in computer science in 2018."},
            {"role": "teach", "text": "My partner's name is James and he works as a doctor at Swedish Medical Center."},
        ],
        "questions": [
            ("What is Sarah's dog's name?", ["Max"]),
            ("Where does Sarah work?", ["Google"]),
            ("Where did Sarah move from?", ["San Francisco"]),
            ("What is Sarah's favorite programming language?", ["Rust"]),
            ("Where did Sarah go to college?", ["MIT"]),
            ("What does James do for work?", ["doctor"]),
            ("Where does James work?", ["Swedish Medical Center"]),
            # Cross-referencing
            ("What breed is Sarah's dog and how old is it?", ["golden retriever", "3"]),
        ],
    },
    {
        "id": "conv_2",
        "description": "Technical project details across turns",
        "turns": [
            {"role": "teach", "text": "Our project codename is Phoenix and it's a distributed database system."},
            {"role": "teach", "text": "The Phoenix system uses a modified Raft consensus protocol for replication across 5 data centers."},
            {"role": "teach", "text": "Current throughput benchmarks show 150,000 transactions per second with 99th percentile latency under 50 milliseconds."},
            {"role": "teach", "text": "The primary storage engine is based on LSM trees with a custom bloom filter implementation that reduces false positive rate to 0.01%."},
            {"role": "teach", "text": "Team lead is Dr. Chen, with 8 engineers working on the project. Target launch date is Q3 2026."},
            {"role": "teach", "text": "The system is written in Go for the core engine and Python for the admin interface and monitoring dashboards."},
        ],
        "questions": [
            ("What is the project codename?", ["Phoenix"]),
            ("What consensus protocol does Phoenix use?", ["Raft"]),
            ("What is the 99th percentile latency?", ["50 milliseconds", "50ms"]),
            ("What is the bloom filter false positive rate?", ["0.01"]),
            ("How many engineers are on the team?", ["8"]),
            ("Who is the team lead?", ["Dr. Chen", "Chen"]),
            ("What languages is Phoenix written in?", ["Go"]),
            ("What is the target launch date?", ["Q3 2026"]),
        ],
    },
    {
        "id": "conv_3",
        "description": "Complex scenario with conflicting and updated information",
        "turns": [
            {"role": "teach", "text": "The quarterly revenue for Acme Corp was $12.5 million, up 15% from last quarter."},
            {"role": "teach", "text": "Acme Corp's main product line is industrial robotics, specifically the RX-500 series."},
            {"role": "teach", "text": "CORRECTION: The quarterly revenue for Acme Corp was actually $13.2 million. The earlier figure of $12.5 million was preliminary and did not include the December contracts."},
            {"role": "teach", "text": "The RX-500 series has three models: RX-500A for assembly, RX-500W for welding, and RX-500P for painting."},
            {"role": "teach", "text": "Acme Corp's main competitor is Zenith Robotics, which reported $9.8 million in quarterly revenue."},
            {"role": "teach", "text": "Acme Corp is headquartered in Detroit, Michigan with manufacturing plants in Toledo, Ohio and Monterrey, Mexico."},
        ],
        "questions": [
            # Should use the corrected figure
            ("What was Acme Corp's quarterly revenue?", ["13.2"]),
            ("What are the three models in the RX-500 series?", ["RX-500A", "RX-500W", "RX-500P"]),
            ("Who is Acme Corp's main competitor?", ["Zenith"]),
            ("Where is Acme Corp headquartered?", ["Detroit"]),
            ("Where are Acme Corp's manufacturing plants?", ["Toledo", "Monterrey"]),
            # Revenue comparison (requires remembering both numbers)
            ("Does Acme Corp have higher revenue than its competitor?", ["yes"]),
        ],
    },
]


class ConversationMemorySuite:
    """Test conversation memory across multi-turn dialogues.

    Facts are scattered across multiple 'turns'. The agent must
    retain and recall information from earlier in the conversation,
    handle corrections/updates, and cross-reference facts.
    """

    def run(self, adapter) -> SuiteResult:
        results = []
        latencies = []

        for conv in _CONVERSATIONS:
            adapter.reset()

            # Teach all turns
            for turn in conv["turns"]:
                adapter.teach(turn["text"])

            # Ask questions
            for question, answer_keywords in conv["questions"]:
                t0 = time.time()
                response = adapter.query(question)
                elapsed_ms = (time.time() - t0) * 1000
                latencies.append(elapsed_ms)

                hit = any(kw.lower() in response.lower() for kw in answer_keywords)

                results.append({
                    "conversation": conv["id"],
                    "question": question,
                    "expected_keywords": answer_keywords,
                    "response": response[:200],
                    "correct": hit,
                    "latency_ms": elapsed_ms,
                })

        correct = sum(1 for r in results if r["correct"])
        accuracy = correct / len(results) if results else 0.0
        p50, p95 = _compute_latency(latencies)

        breakdown = {}
        for conv in _CONVERSATIONS:
            cid = conv["id"]
            conv_results = [r for r in results if r["conversation"] == cid]
            breakdown[cid] = sum(1 for r in conv_results if r["correct"]) / len(conv_results) if conv_results else 0.0

        return SuiteResult(
            suite_id="conversation_memory",
            total=len(results),
            correct=correct,
            accuracy=accuracy,
            details=results,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            breakdown=breakdown,
        )


# ---------------------------------------------------------------------------
# Suite 4: Noise Robustness — Answer with Many Distractors
# ---------------------------------------------------------------------------

_NOISE_CASES = [
    {
        "target_facts": [
            "The Treaty of Westphalia was signed in 1648, ending the Thirty Years' War in the Holy Roman Empire.",
            "The treaty established the principle of state sovereignty, which remains a cornerstone of international law.",
        ],
        "distractors": [
            "The Congress of Vienna took place in 1814-1815 after the Napoleonic Wars.",
            "The Treaty of Versailles was signed in 1919, ending World War I.",
            "The Peace of Augsburg in 1555 allowed rulers to choose between Lutheranism and Catholicism.",
            "The Edict of Nantes was issued by Henry IV of France in 1598.",
            "The Treaty of Utrecht was signed in 1713, ending the War of Spanish Succession.",
            "The Treaty of Tordesillas in 1494 divided newly discovered lands between Portugal and Spain.",
            "The Geneva Conventions established standards for humanitarian treatment during war.",
            "The Hague Conventions of 1899 and 1907 set laws of war and war crimes.",
            "The Treaty of Ghent ended the War of 1812 between the United States and the United Kingdom.",
            "The Treaty of Paris in 1783 ended the American Revolutionary War.",
            "The Munich Agreement of 1938 ceded the Sudetenland to Germany.",
            "The Treaty of Brest-Litovsk was signed in 1918 between Russia and the Central Powers.",
            "The Camp David Accords were signed in 1978 by Egypt and Israel.",
            "The Treaty of Nanking in 1842 ended the First Opium War.",
            "The North Atlantic Treaty was signed in 1949, creating NATO.",
        ],
        "questions": [
            ("When was the Treaty of Westphalia signed?", ["1648"]),
            ("What war did the Treaty of Westphalia end?", ["Thirty Years"]),
            ("What principle did the Treaty of Westphalia establish?", ["sovereignty"]),
        ],
    },
    {
        "target_facts": [
            "CRISPR-Cas9 was adapted for genome editing by Jennifer Doudna and Emmanuelle Charpentier, who won the 2020 Nobel Prize in Chemistry.",
            "CRISPR works by using a guide RNA to direct the Cas9 protein to a specific location in the genome, where it makes a double-strand break.",
            "Potential applications of CRISPR include treating genetic diseases like sickle cell disease, developing drought-resistant crops, and controlling mosquito populations.",
        ],
        "distractors": [
            "PCR (Polymerase Chain Reaction) was invented by Kary Mullis in 1983.",
            "The Human Genome Project was completed in 2003 at a cost of $2.7 billion.",
            "Gene therapy involves replacing a faulty gene with a healthy copy.",
            "Restriction enzymes were discovered in the 1970s and became the foundation of genetic engineering.",
            "RNA interference (RNAi) was discovered by Andrew Fire and Craig Mello in 1998.",
            "The lac operon model was proposed by Jacob and Monod in 1961.",
            "Dolly the sheep was cloned in 1996 at the Roslin Institute in Scotland.",
            "Southern blotting was developed by Edwin Southern in 1975 for DNA detection.",
            "The Central Dogma of molecular biology describes the flow of genetic information from DNA to RNA to protein.",
            "Gel electrophoresis separates DNA fragments by size using an electric current.",
            "Sanger sequencing was the primary method for the Human Genome Project.",
            "Next-generation sequencing can process millions of DNA fragments simultaneously.",
        ],
        "questions": [
            ("Who developed CRISPR-Cas9 for genome editing?", ["Doudna", "Charpentier"]),
            ("How does CRISPR work?", ["guide RNA", "Cas9"]),
            ("What Nobel Prize did the CRISPR developers win?", ["2020", "Chemistry"]),
            ("What diseases can CRISPR potentially treat?", ["sickle cell"]),
        ],
    },
]


class NoiseRobustnessSuite:
    """Test answer accuracy when target facts are buried among many distractors.

    Each case has 2-3 relevant facts and 12-15 distractors on related topics.
    The agent must find and use the correct facts despite high noise.
    """

    def run(self, adapter) -> SuiteResult:
        results = []
        latencies = []
        rng = random.Random(42)

        for case in _NOISE_CASES:
            adapter.reset()

            # Combine target + distractors and shuffle
            all_facts = list(case["target_facts"]) + list(case["distractors"])
            rng.shuffle(all_facts)

            for fact in all_facts:
                adapter.teach(fact)

            for question, answer_keywords in case["questions"]:
                t0 = time.time()
                response = adapter.query(question)
                elapsed_ms = (time.time() - t0) * 1000
                latencies.append(elapsed_ms)

                hit = any(kw.lower() in response.lower() for kw in answer_keywords)

                results.append({
                    "question": question,
                    "expected_keywords": answer_keywords,
                    "response": response[:200],
                    "correct": hit,
                    "latency_ms": elapsed_ms,
                })

        correct = sum(1 for r in results if r["correct"])
        accuracy = correct / len(results) if results else 0.0
        p50, p95 = _compute_latency(latencies)

        return SuiteResult(
            suite_id="noise_robustness",
            total=len(results),
            correct=correct,
            accuracy=accuracy,
            details=results,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
        )


# ---------------------------------------------------------------------------
# Suite 5: Multi-Hop over Real Text (no chain patterns)
# ---------------------------------------------------------------------------

_MULTIHOP_REAL_CASES = [
    {
        "facts": [
            "Barack Obama was the 44th president of the United States.",
            "Barack Obama was born in Honolulu, Hawaii on August 4, 1961.",
            "Honolulu is the capital and largest city of the U.S. state of Hawaii.",
            "Hawaii became the 50th U.S. state on August 21, 1959.",
            "The University of Hawaii at Manoa is located in Honolulu.",
        ],
        "question": "The 44th president was born in a city. What state is that city the capital of?",
        "answer_keywords": ["Hawaii"],
        "hops": 3,
    },
    {
        "facts": [
            "The Mona Lisa was painted by Leonardo da Vinci.",
            "Leonardo da Vinci was born in Vinci, a town in the Republic of Florence.",
            "The Republic of Florence was a medieval city-state in what is now Tuscany, Italy.",
            "The Mona Lisa is displayed at the Louvre Museum in Paris, France.",
            "The Louvre Museum is the world's largest art museum and a historic monument.",
        ],
        "question": "The painter of the Mona Lisa was born in a town. What larger historical entity was that town part of?",
        "answer_keywords": ["Republic of Florence", "Florence"],
        "hops": 2,
    },
    {
        "facts": [
            "Albert Einstein developed the theory of general relativity.",
            "Einstein was awarded the Nobel Prize in Physics in 1921 for his discovery of the photoelectric effect.",
            "Einstein was born in Ulm, in the Kingdom of Württemberg in the German Empire.",
            "In 1933, Einstein emigrated to the United States and took a position at the Institute for Advanced Study in Princeton, New Jersey.",
            "The Institute for Advanced Study was founded in 1930 by educator Abraham Flexner.",
        ],
        "question": "Einstein moved to a research institute in the US. Who founded that institute?",
        "answer_keywords": ["Flexner", "Abraham Flexner"],
        "hops": 2,
    },
    {
        "facts": [
            "Amazon was founded by Jeff Bezos on July 5, 1994, in Bellevue, Washington.",
            "Jeff Bezos graduated from Princeton University in 1986 with degrees in electrical engineering and computer science.",
            "Princeton University is a private Ivy League research university in Princeton, New Jersey.",
            "Princeton University was founded in 1746 as the College of New Jersey.",
            "Amazon's headquarters is located in Seattle, Washington.",
        ],
        "question": "The founder of Amazon attended a university. When was that university founded?",
        "answer_keywords": ["1746"],
        "hops": 2,
    },
    {
        "facts": [
            "Penicillin was discovered by Alexander Fleming in 1928 at St Mary's Hospital in London.",
            "Alexander Fleming was born on 6 August 1881 in Lochfield, Ayrshire, Scotland.",
            "Fleming shared the 1945 Nobel Prize in Physiology or Medicine with Howard Florey and Ernst Boris Chain.",
            "Howard Florey was an Australian pharmacologist who developed penicillin for clinical use at the University of Oxford.",
            "The University of Oxford is the oldest university in the English-speaking world, with teaching dating back to 1096.",
        ],
        "question": "Fleming shared the Nobel Prize with someone who worked at a university. How old is that university?",
        "answer_keywords": ["1096", "oldest"],
        "hops": 3,
    },
    {
        "facts": [
            "SpaceX was founded in 2002 by Elon Musk with the goal of reducing space transportation costs.",
            "Elon Musk was born in Pretoria, South Africa on June 28, 1971.",
            "SpaceX's Falcon 9 rocket has completed over 200 successful launches.",
            "The Falcon Heavy rocket is SpaceX's most powerful operational rocket, capable of lifting 63,800 kg to low Earth orbit.",
            "SpaceX headquarters and primary manufacturing facility is located in Hawthorne, California.",
        ],
        "question": "The founder of SpaceX was born in which country?",
        "answer_keywords": ["South Africa"],
        "hops": 2,
    },
    {
        "facts": [
            "The Python programming language was created by Guido van Rossum.",
            "Guido van Rossum first released Python in 1991 while working at Centrum Wiskunde & Informatica (CWI) in the Netherlands.",
            "CWI is the national research institute for mathematics and computer science in the Netherlands, founded in 1946.",
            "Python was named after the BBC television show Monty Python's Flying Circus, not after the snake.",
            "Guido van Rossum was born on 31 January 1956 in Haarlem, Netherlands.",
        ],
        "question": "Python was created by someone working at a research institute. When was that institute founded?",
        "answer_keywords": ["1946"],
        "hops": 2,
    },
]


class RealMultiHopSuite:
    """Multi-hop reasoning over real-world facts (not structured chains).

    Unlike synthetic "Alpha KNOWS Bravo" chains, these require the agent to:
    - Resolve entity references across sentences
    - Follow implicit connections (not explicit KNOWS/LIKES predicates)
    - Handle natural language with varied phrasing
    """

    def run(self, adapter) -> SuiteResult:
        results = []
        latencies = []
        hop_results = {}

        for case in _MULTIHOP_REAL_CASES:
            adapter.reset()

            # Teach facts (shuffled to avoid position bias)
            rng = random.Random(42)
            facts = list(case["facts"])
            rng.shuffle(facts)
            for fact in facts:
                adapter.teach(fact)

            t0 = time.time()
            response = adapter.query(case["question"])
            elapsed_ms = (time.time() - t0) * 1000
            latencies.append(elapsed_ms)

            hit = any(kw.lower() in response.lower() for kw in case["answer_keywords"])
            hops = case["hops"]
            hop_results.setdefault(hops, []).append(hit)

            results.append({
                "question": case["question"],
                "expected_keywords": case["answer_keywords"],
                "response": response[:200],
                "correct": hit,
                "hops": hops,
                "latency_ms": elapsed_ms,
            })

        correct = sum(1 for r in results if r["correct"])
        accuracy = correct / len(results) if results else 0.0
        p50, p95 = _compute_latency(latencies)

        breakdown = {}
        for h, hits in hop_results.items():
            breakdown[f"{h}-hop"] = sum(hits) / len(hits) if hits else 0.0

        return SuiteResult(
            suite_id="real_multihop",
            total=len(results),
            correct=correct,
            accuracy=accuracy,
            details=results,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            breakdown=breakdown,
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

_SUITES = {
    "hotpotqa": lambda args: HotpotQASuite(
        n_questions=args.n_questions if hasattr(args, "n_questions") else 50,
    ),
    "wiki_recall": lambda args: WikiRecallSuite(),
    "conversation_memory": lambda args: ConversationMemorySuite(),
    "noise_robustness": lambda args: NoiseRobustnessSuite(),
    "real_multihop": lambda args: RealMultiHopSuite(),
}

_SUITE_WEIGHTS = {
    "hotpotqa": 0.30,
    "wiki_recall": 0.15,
    "conversation_memory": 0.20,
    "noise_robustness": 0.15,
    "real_multihop": 0.20,
}


def run_real_world_benchmark(adapter_class, args):
    """Run the real-world benchmark suite."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Determine device
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = adapter_class(device=device)

    # Determine which suites to run
    if args.suite:
        suite_names = [args.suite]
    elif args.quick:
        suite_names = ["wiki_recall", "conversation_memory", "noise_robustness", "real_multihop"]
    else:
        suite_names = list(_SUITES.keys())

    # Override n_questions for quick mode
    if args.quick:
        args.n_questions = 10

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    output_dir = Path(__file__).parent / "runs" / f"realworld-{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"NEXUS-4 Real-World Benchmark — {run_id}")
    print(f"  Suites:  {suite_names}")
    print(f"  Device:  {device}")
    print(f"  Output:  {output_dir}")
    print("=" * 70)

    all_results = {}
    overall_score = 0.0
    total_weight = 0.0

    for suite_name in suite_names:
        print(f"\n{'─' * 50}")
        print(f"Running: {suite_name}")
        print(f"{'─' * 50}")

        suite = _SUITES[suite_name](args)
        result = suite.run(adapter)

        all_results[suite_name] = result
        weight = _SUITE_WEIGHTS.get(suite_name, 0.0)
        overall_score += result.accuracy * weight
        total_weight += weight

        print(f"  Score:    {result.accuracy:.4f} ({result.correct}/{result.total})")
        print(f"  Latency:  p50={result.latency_p50_ms:.0f}ms  p95={result.latency_p95_ms:.0f}ms")
        if result.breakdown:
            for k, v in result.breakdown.items():
                print(f"    {k}: {v:.4f}")

    if total_weight > 0:
        overall_score /= total_weight

    print(f"\n{'=' * 70}")
    print(f"OVERALL SCORE: {overall_score:.4f}")
    print(f"{'=' * 70}")

    # Per-suite summary
    print(f"\n{'Suite':<25} {'Score':>8} {'Weight':>8} {'Correct':>10}")
    print("─" * 55)
    for name in suite_names:
        r = all_results[name]
        w = _SUITE_WEIGHTS.get(name, 0.0)
        print(f"{name:<25} {r.accuracy:>8.4f} {w:>8.2f} {r.correct:>4}/{r.total:<4}")

    # Save results
    output = {
        "run_id": run_id,
        "overall_score": overall_score,
        "suites": {},
    }
    for name, result in all_results.items():
        output["suites"][name] = {
            "accuracy": result.accuracy,
            "total": result.total,
            "correct": result.correct,
            "latency_p50_ms": result.latency_p50_ms,
            "latency_p95_ms": result.latency_p95_ms,
            "breakdown": result.breakdown,
        }

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(output, f, indent=2)

    # Save detailed results
    details = {}
    for name, result in all_results.items():
        details[name] = result.details
    with open(output_dir / "details.json", "w") as f:
        json.dump(details, f, indent=2, default=str)

    print(f"\nResults saved to: {output_dir}")
    return overall_score


def main():
    parser = argparse.ArgumentParser(description="Nexus-4 Real-World Benchmark")
    parser.add_argument("--suite", type=str, default=None, help="Run a single suite")
    parser.add_argument("--quick", action="store_true", help="Quick mode (fewer questions)")
    parser.add_argument("--n-questions", type=int, default=50, dest="n_questions",
                        help="Number of HotpotQA questions (default: 50)")
    args = parser.parse_args()

    # Add nexus-4 to path
    nexus4_dir = Path(__file__).resolve().parent.parent
    if str(nexus4_dir) not in sys.path:
        sys.path.insert(0, str(nexus4_dir))

    from benchmarks.adapter import Nexus4Adapter
    run_real_world_benchmark(Nexus4Adapter, args)


if __name__ == "__main__":
    main()
