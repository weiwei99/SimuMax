"""Request state for the inference serving simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


class ReqState:
    WAITING = "WAITING"     # arrived, prefill not started
    PREFILL = "PREFILL"     # prefill in progress (possibly chunked)
    DECODE = "DECODE"       # autoregressive generation
    FINISHED = "FINISHED"
    PREEMPTED = "PREEMPTED"  # evicted from KV, must re-prefill


@dataclass
class Request:
    req_id: int
    arrival_ms: float
    input_len: int
    output_len: int

    state: str = ReqState.WAITING
    prompt_processed: int = 0        # prompt tokens prefilled so far
    generated: float = 0.0           # output tokens produced (fractional for MTP)
    # timing (ms, simulation clock)
    first_token_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    decode_iters: int = 0
    token_times: List[float] = field(default_factory=list)

    @property
    def context_len(self) -> int:
        """Current KV context length = processed prompt + generated tokens."""
        return self.prompt_processed + int(self.generated)

    @property
    def remaining_prefill(self) -> int:
        return max(0, self.input_len - self.prompt_processed)

    @property
    def prefill_done(self) -> bool:
        return self.prompt_processed >= self.input_len

    @property
    def output_done(self) -> bool:
        return self.generated >= self.output_len

    @property
    def ttft_ms(self) -> Optional[float]:
        if self.first_token_ms is None:
            return None
        return self.first_token_ms - self.arrival_ms

    @property
    def tpot_ms(self) -> Optional[float]:
        """Mean time per output token (excluding the first / prefill token)."""
        if self.first_token_ms is None or self.finish_ms is None:
            return None
        n = self.generated - 1
        if n <= 0:
            return None
        return (self.finish_ms - self.first_token_ms) / n

    @property
    def e2e_ms(self) -> Optional[float]:
        if self.finish_ms is None:
            return None
        return self.finish_ms - self.arrival_ms
