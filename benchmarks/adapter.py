"""Clean adapter wrapping the Nexus-4 agent for benchmarking.

No shortcuts — all queries go through the real agent pipeline.
"""

import re
import sys
from pathlib import Path

# Ensure nexus-4 root is importable
_NEXUS4_DIR = Path(__file__).resolve().parent.parent
if str(_NEXUS4_DIR) not in sys.path:
    sys.path.insert(0, str(_NEXUS4_DIR))

# Sentence-splitting regex: split on period/question/exclamation followed by space+capital
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

# Minimum sentence length to store (skip fragments)
_MIN_SENT_LEN = 20


class Nexus4Adapter:
    """Wraps the actual Nexus4Agent for benchmark evaluation."""

    agent_name = "nexus-4"

    def __init__(self, device="cpu", lora_adapter_path=None, **kwargs):
        self.device = device
        self._agent = None
        self.model_name = "Qwen/Qwen2.5-7B-Instruct"
        self.lora_adapter_path = lora_adapter_path

    def _ensure_loaded(self):
        if self._agent is not None:
            return
        from nexus4.config import Nexus4Config
        from nexus4.agent import Nexus4Agent
        cfg = Nexus4Config()
        if self.lora_adapter_path:
            cfg.lora_adapter_path = self.lora_adapter_path
        self._agent = Nexus4Agent(config=cfg, device=self.device)

    def reset(self):
        self._ensure_loaded()
        self._agent.reset()

    def teach(self, text: str):
        self._ensure_loaded()
        self._agent.memory.store(text, slot_type="fact")

    def query(self, text: str) -> str:
        self._ensure_loaded()
        return self._agent.interact(text)
