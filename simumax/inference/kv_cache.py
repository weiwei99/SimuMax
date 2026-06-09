"""Paged KV-cache manager — the HBM admission/capacity substrate.

Capacity (not bandwidth) drives how many sequences/tokens fit:
    total_kv_bytes = mem_gbs * kv_cache_mem_fraction - weight_bytes_per_device
    bytes_per_token = model.kv_cache_bytes_per_token(tp, kv_cache_dtype)  [all layers]
    bytes_per_page  = bytes_per_token * page_size
    num_total_pages = floor(total_kv_bytes / bytes_per_page)

This is the source of the max-batch / KV-capacity metric and of admission and
preemption decisions in the scheduler.
"""
from __future__ import annotations

import math
from typing import Dict


class PagedKVCacheManager:
    def __init__(self, total_kv_bytes: float, bytes_per_token: float, page_size: int):
        self.bytes_per_token = float(bytes_per_token)
        self.page_size = int(page_size)
        self.bytes_per_page = self.bytes_per_token * self.page_size
        self.total_kv_bytes = max(0.0, float(total_kv_bytes))
        self.num_total_pages = int(self.total_kv_bytes // self.bytes_per_page) if self.bytes_per_page > 0 else 0
        self._alloc: Dict[int, int] = {}  # req_id -> pages held
        self.used_pages = 0

    # --- capacity queries ---
    @property
    def free_pages(self) -> int:
        return self.num_total_pages - self.used_pages

    def pages_for(self, context_len: int) -> int:
        return math.ceil(max(1, context_len) / self.page_size)

    def max_concurrent_seqs(self, avg_context_len: int) -> int:
        per = self.pages_for(avg_context_len)
        return self.num_total_pages // per if per > 0 else 0

    @property
    def kv_cache_gb(self) -> float:
        return self.total_kv_bytes / 1e9

    @property
    def utilization(self) -> float:
        return self.used_pages / self.num_total_pages if self.num_total_pages else 0.0

    # --- allocation ---
    def can_fit(self, req_id: int, context_len: int) -> bool:
        need = self.pages_for(context_len)
        have = self._alloc.get(req_id, 0)
        return (need - have) <= self.free_pages

    def reserve(self, req_id: int, context_len: int) -> bool:
        """Grow (or first-allocate) a request's pages to cover context_len."""
        need = self.pages_for(context_len)
        have = self._alloc.get(req_id, 0)
        delta = need - have
        if delta <= 0:
            return True
        if delta > self.free_pages:
            return False
        self._alloc[req_id] = need
        self.used_pages += delta
        return True

    def free(self, req_id: int) -> None:
        pages = self._alloc.pop(req_id, 0)
        self.used_pages -= pages
        if self.used_pages < 0:
            self.used_pages = 0
