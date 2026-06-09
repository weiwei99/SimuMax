"""Phase 6: paged KV-cache manager arithmetic + admission/preemption."""
import os

import pytest

from simumax.inference.kv_cache import PagedKVCacheManager


def test_capacity_math():
    # 10 GB budget, 1 KB/token, page=16 -> 16 KB/page -> 655360 pages
    kv = PagedKVCacheManager(total_kv_bytes=10e9, bytes_per_token=1024, page_size=16)
    assert kv.bytes_per_page == 1024 * 16
    assert kv.num_total_pages == int(10e9 // (1024 * 16))
    assert kv.free_pages == kv.num_total_pages
    # max concurrent at 4096-token context
    assert kv.max_concurrent_seqs(4096) == kv.num_total_pages // (4096 // 16)


def test_reserve_grow_and_free():
    kv = PagedKVCacheManager(total_kv_bytes=16 * 1024 * 100, bytes_per_token=1024, page_size=16)
    assert kv.num_total_pages == 100
    assert kv.reserve(req_id=1, context_len=16)   # 1 page
    assert kv.used_pages == 1
    assert kv.reserve(req_id=1, context_len=32)   # grow to 2 pages
    assert kv.used_pages == 2
    assert kv.reserve(req_id=1, context_len=20)   # already covered (2 pages)
    assert kv.used_pages == 2
    kv.free(1)
    assert kv.used_pages == 0
    assert kv.free_pages == 100


def test_reserve_rejects_when_full():
    kv = PagedKVCacheManager(total_kv_bytes=16 * 1024 * 4, bytes_per_token=1024, page_size=16)
    assert kv.num_total_pages == 4
    assert kv.reserve(1, 16 * 4)   # 4 pages -> full
    assert kv.free_pages == 0
    assert not kv.can_fit(2, 16)   # nothing left
    assert not kv.reserve(2, 16)


def test_zero_budget_is_infeasible():
    kv = PagedKVCacheManager(total_kv_bytes=0, bytes_per_token=1024, page_size=16)
    assert kv.num_total_pages == 0
    assert not kv.reserve(1, 16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
