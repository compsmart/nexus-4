#!/usr/bin/env python3
"""Fine-tune Qwen2.5-7B-Instruct with QLoRA for Nexus-4's retrieval-augmented QA.

Trains the model to produce short, extractive answers from [Retrieved Memory] context.
Uses HotpotQA dev set formatted in Nexus-4's exact prompt template.

Usage:
    python finetune/train_lora.py                    # Full training
    python finetune/train_lora.py --n_examples 100   # Quick test
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Nexus-4's system prompt (must match agent.py exactly)
SYSTEM_PROMPT = """You are NEXUS-4, an advanced AI assistant with dual-stream persistent memory and dynamic multi-hop reasoning.

You have access to your memory — a network of interconnected facts stored in both structured and latent forms. When [Retrieved Memory] appears below, those are facts you know. Trust them fully.

CRITICAL RULES:
1. If the answer IS in [Retrieved Memory], use it confidently and directly.
2. If the answer is NOT in [Retrieved Memory], say "That information is not in my memory."
3. NEVER fabricate facts, names, numbers, or URLs.
4. When the user teaches you something new, acknowledge it and remember it.
5. Be concise: 1-3 sentences unless more detail is requested.
6. For multi-hop questions, reason step-by-step using the narrative chain provided.

Available tools (invoke with [TOOL_CALL: name | argument]):
- remember | fact1; fact2; fact3 — Store new facts (semicolon-separated)
- correct | wrong info | correct info — Fix an incorrect memory
- think | question — Reason through a complex question step by step
"""


def format_hotpot_example(example: dict) -> dict | None:
    """Convert a HotpotQA example into a Nexus-4 training conversation.

    Returns a dict with 'messages' in chat format, or None if invalid.
    """
    question = example.get("question", "")
    answer = example.get("answer", "")
    context = example.get("context", {})

    if not question or not answer:
        return None

    # Build [Retrieved Memory] from context paragraphs
    titles = context.get("title", [])
    sentences_list = context.get("sentences", [])

    if not titles or not sentences_list:
        return None

    # Format paragraphs like our benchmark does: [Title] sentences...
    paragraphs = []
    for title, sentences in zip(titles, sentences_list):
        text = " ".join(sentences)
        paragraphs.append(f"[{title}] {text}")

    if not paragraphs:
        return None

    # Build the narrative context (mirroring chain_of_memory._build_narrative)
    parts = []
    for i, para in enumerate(paragraphs):
        if i == 0:
            parts.append(para)
        else:
            parts.append(f"Furthermore, {para}")
    narrative = " ".join(parts)

    # Build the context block
    context_block = f"[Retrieved Memory]\n{narrative}"
    user_msg = f"{context_block}\n\nUser: {question}"

    # Target: short extractive answer
    # For yes/no: "Yes" or "No" + brief explanation
    # For entities: just the entity name
    if answer.lower() in ("yes", "no"):
        assistant_msg = answer
    else:
        assistant_msg = answer

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]

    return {"messages": messages}


def build_training_data(n_examples: int = 2000, seed: int = 42) -> list[dict]:
    """Load HotpotQA and format as Nexus-4 training examples."""
    log.info("Loading HotpotQA dataset...")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")

    # Shuffle and take n_examples
    random.seed(seed)
    indices = list(range(len(ds)))
    random.shuffle(indices)

    examples = []
    for idx in indices:
        if len(examples) >= n_examples:
            break
        formatted = format_hotpot_example(ds[idx])
        if formatted:
            examples.append(formatted)

    log.info("Built %d training examples from HotpotQA", len(examples))
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_examples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--output_dir", type=str, default="finetune/nexus4-lora")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    # Build training data
    examples = build_training_data(args.n_examples)

    # Save training data for inspection
    data_path = Path(args.output_dir) / "train_data.json"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with open(data_path, "w") as f:
        json.dump(examples[:5], f, indent=2)  # save 5 samples for inspection
    log.info("Saved sample training data to %s", data_path)

    # Load tokenizer
    log.info("Loading tokenizer: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model in 4-bit
    log.info("Loading model in 4-bit: %s", args.model_name)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    model = prepare_model_for_kbit_training(model)

    # LoRA config — target attention projections
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Convert to prompt-completion format for completion_only_loss
    # Prompt = system + user (via chat template), Completion = assistant answer
    from datasets import Dataset

    prompt_completion_examples = []
    for ex in examples:
        msgs = ex["messages"]
        # Build prompt using chat template (system + user messages, with generation prompt)
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        # Completion is just the assistant answer
        completion_text = msgs[-1]["content"]
        prompt_completion_examples.append({
            "prompt": prompt_text,
            "completion": completion_text,
        })

    train_ds = Dataset.from_list(prompt_completion_examples)

    # Training arguments (trl 0.29+: SFTConfig replaces TrainingArguments)
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        report_to="none",
        max_length=args.max_seq_length,
        gradient_checkpointing=False,
        completion_only_loss=True,  # Only train on completion tokens, not prompt
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )

    log.info("Starting training: %d examples, %d epochs", len(examples), args.epochs)
    trainer.train()

    # Save LoRA adapter
    adapter_path = Path(args.output_dir) / "adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    log.info("Saved LoRA adapter to %s", adapter_path)

    print(f"\n{'='*60}")
    print(f"Training complete! Adapter saved to: {adapter_path}")
    print(f"To use in Nexus-4, set config.lora_adapter_path = '{adapter_path}'")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
