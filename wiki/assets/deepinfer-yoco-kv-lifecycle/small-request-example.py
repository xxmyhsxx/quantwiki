"""NumPy CPU teaching arithmetic for pinned DeepInfer YoCo/cache lifetimes.

Reuse A's IDs/progress; give a legal six-layer topology and synthetic 2D features.
Norm uses FP64 and epsilon0, RoPE is identity, quantization/packing are omitted.
No upstream/PyTorch/model/GPU/graph/streams/allocator or performance is executed.
Reference counts and stale-output guards below illustrate selected C++ rules;
they are not a concurrent engine or a verification of real in-flight safety.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


assets = Path(__file__).resolve().parents[1]
with redirect_stdout(StringIO()):
    budget = runpy.run_path(str(assets / "deepinfer-dynamic-draft-budget" / "small-request-example.py"))
    dspark = runpy.run_path(str(assets / "deepinfer-dspark-speculative-decoding" / "small-request-example.py"))

kv_map = [0, 1, 2, 2, 2, 2]
index_k_map = [0, 1, 2, 2, 4, 4]
topk_map = [0, 1, 2, 3, 4, 4]
boundary, window, nextn = 2, 2, 3
backtrack = nextn + 1
swa_size, state_size = window + backtrack, 2 + backtrack - 1
block_size, block_table = 4, np.array([2, 5, 7])  # Given owned IDs; block stores all layer streams.


def validate(fine, coarse):
    latest = None
    for layer, source in enumerate(fine):
        if source == layer:
            latest = layer
        assert source == latest
        assert coarse[source] == coarse[layer]


validate(topk_map, index_k_map)
validate(index_k_map, kv_map)
assert kv_map[boundary] == boundary
try:
    validate([0, 1, 2, 3, 2, 2], kv_map)  # consumer jumps across nearer source3
    raise RuntimeError("invalid topology was accepted")
except AssertionError:
    pass


def norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True))


def physical(group):
    per_block = block_size // 2
    return int(block_table[group // per_block] * per_block + group % per_block)


tokens = np.r_[budget["committed_before"], budget["drafts"], 0]  # extra given continuation for rollback exercise
shared = np.column_stack((np.arange(len(tokens)) * .1 + 1, tokens * .2 + 1))
shared[6:8] = [[1., 2.], [3., 4.]]  # Given first-consumer attn-norm features.
current = [shared + layer * np.array([.2, -.05]) for layer in range(6)]
current[boundary] = shared.copy()
saved_shared = current[boundary].copy()  # analogue of the boundary BF16 clone
current_copy = current[boundary].copy()
current_copy.fill(0)
assert not np.shares_memory(saved_shared, current_copy)
np.testing.assert_array_equal(saved_shared[6:8], [[1, 2], [3, 4]])


class CacheExercise:
    def __init__(self):
        self.swa = np.full((6, swa_size, 2), np.nan)
        self.swa_tags = np.full((6, swa_size), -1)
        self.ca, self.state, self.state_tags = {}, {}, {}
        self.index = {}
        for layer, source in enumerate(kv_map):
            if layer == source:
                self.ca[layer] = np.full((16, 2), np.nan)
                self.state[layer] = np.full((state_size, 2, 2), np.nan)  # [ring, score/latent, channel]
                self.state_tags[layer] = np.full(state_size, -1)
            else:
                self.ca[layer] = self.ca[source]  # shared cache, NO separate compressor state
        for layer, source in enumerate(index_k_map):
            self.index[layer] = np.full((16, 2), np.nan) if layer == source else self.index[source]
        self.raw_group = {}

    def write(self, positions, shared_rows=None):
        values = saved_shared.copy() if shared_rows is None else shared_rows
        positions = list(positions)
        # All layer SWA caches are distinct. Consumer layers share input, not W or slots.
        for layer in range(6):
            for pos in positions:
                x = values[pos] if layer >= boundary else current[layer][pos]
                self.swa[layer, pos % swa_size] = norm(x @ np.diag([layer + 1, 1.]))
                self.swa_tags[layer, pos % swa_size] = pos
        # Store the whole score/latent batch before computing complete groups.
        for source in sorted(set(kv_map)):
            for pos in positions:
                x = values[pos] if source >= boundary else current[source][pos]
                score = np.log([3., 1.]) if pos % 2 else np.log([1., 3.])
                latent = x if source >= boundary else x * (source + 1)
                self.state[source][pos % state_size] = [score, latent]
                self.state_tags[source][pos % state_size] = pos
            for pos in positions:
                if pos % 2 == 0:
                    continue  # actual metadata uses store slot -1
                pair = np.array([pos - 1, pos])
                slots = pair % state_size
                np.testing.assert_array_equal(self.state_tags[source][slots], pair)
                score, latent = self.state[source][slots, 0], self.state[source][slots, 1]
                weight = np.exp(score - score.max(axis=0))
                weight /= weight.sum(axis=0)
                raw = (weight * latent).sum(axis=0)
                self.raw_group[source, pos // 2] = raw
                pre_rope = norm(raw)
                self.ca[source][physical(pos // 2)] = pre_rope
                for ik_source in sorted(set(index_k_map)):
                    if kv_map[ik_source] == source:
                        # Given distinct index projections. Actual source uses KProject + norm/RoPE/cast.
                        k_proj = np.diag([1., 1.]) if ik_source != 4 else np.diag([2., -1.])
                        self.index[ik_source][physical(pos // 2)] = norm(pre_rope @ k_proj)


def seeded_cache():
    cache = CacheExercise()
    # Initialize through short Decode-sized calls; a long Prefill uses another kernel.
    for start in range(0, 6, 2):
        cache.write(range(start, start + 2))
    return cache


q2 = seeded_cache()
q2.write([6, 7])  # primary graph/budget branch: inputs [2,3], q=2
np.testing.assert_allclose(q2.raw_group[2, 3], [2.5, 2.5])
np.testing.assert_allclose(q2.ca[2][physical(3)], [1., 1.])
assert q2.ca[3] is q2.ca[2] and q2.ca[5] is q2.ca[2]
assert 3 not in q2.state and 4 not in q2.state and 5 not in q2.state
assert not np.shares_memory(q2.swa[2], q2.swa[3])
assert not np.allclose(q2.swa[2, 6 % swa_size], q2.swa[3, 6 % swa_size])
assert q2.index[3] is q2.index[2] and q2.index[5] is q2.index[4]
assert not np.allclose(q2.index[2][physical(3)], q2.index[4][physical(3)])
queries = [norm(h[6]) for h in current]
assert not np.allclose(queries[2], queries[3])
topk_rows = [None] * 6
for layer, source in enumerate(topk_map):
    if source != layer:
        topk_rows[layer] = topk_rows[source]
    else:
        # Query at position6 sees only floor((6+1)/2)=3 groups; group3 is future.
        keys = np.stack([q2.index[layer][physical(g)] for g in range(3)])
        scores = np.maximum(keys @ queries[layer], 0)
        topk_rows[layer] = np.array([physical(int(scores.argmax()))])
assert topk_rows[5] is topk_rows[4] and topk_rows[3] is not topk_rows[2]

# Prefill temporary reuse: compressed region is retained; layer-local SWA region changes.
prefill = np.zeros((8, 2))  # old SWA2 | current SWA2 | compressed4
prefill[4:] = np.stack([q2.ca[2][physical(g)] for g in range(4)])
main_snapshot = prefill[4:].copy()
source_loaded = prefill
consumer_loaded = source_loaded
consumer_loaded[:4] = 123.  # stand-in for loading/writing L3's own SWA region
assert consumer_loaded is source_loaded
np.testing.assert_array_equal(consumer_loaded[4:], main_snapshot)
# Long prefill can overwrite old ring entries: load old SWA before storing the new chunk.
labels = np.arange(6)
old_swa_loaded = labels[[4, 5]].copy()
for pos in range(6, 12):
    labels[pos % swa_size] = pos
np.testing.assert_array_equal(old_swa_loaded, [4, 5])
np.testing.assert_array_equal(labels[[4, 5]], [10, 11])

# Alternative q4 branch from the same starting state, NOT a later step of q2.
q4 = seeded_cache()
q4.write(range(6, 10))
np.testing.assert_array_equal([(p + 1) // 2 for p in range(6, 10)], [3, 4, 4, 5])
assert dspark["accepted_count"] == 1
valid_length = budget["cache_before"] + dspark["accepted_count"] + 1
assert valid_length == 8
valid_groups = valid_length // 2
valid_slots = [physical(g) for g in range(valid_groups)]
assert valid_slots == [4, 5, 10, 11] and physical(4) == 14
stale_group = q4.ca[2][14].copy()  # group(8,9) exists physically but is outside validity
raw_tail = q4.raw_group[2, 4].copy()
assert 14 not in valid_slots
# top-k must use the effective end even when dirty tail scores are huge.
dirty_scores = np.array([1., 2., 3., 4., 1e9])
assert dirty_scores[:valid_groups].argmax() == 3 and dirty_scores.argmax() == 4
corrected_shared = saved_shared.copy()
corrected_shared[8:10] = [[5., 1.], [7., 3.]]  # given features after correction ID0/new next token
q4.write([8], corrected_shared)
np.testing.assert_array_equal(q4.ca[2][14], stale_group)  # half group does not publish a replacement
assert (8 + 1) // 2 == 4
q4.write([9], corrected_shared)
np.testing.assert_allclose(q4.raw_group[2, 4], [6.5, 1.5])
assert not np.allclose(q4.raw_group[2, 4], raw_tail)
assert not np.allclose(q4.ca[2][14], stale_group)
assert q4.ca[3] is q4.ca[2]  # consumers observe the overwritten shared value

# Immediate rejection: new q4 at7..10 must retain previous half-group state at6.
immediate = seeded_cache()
immediate.write(range(6, 10))
extended = np.vstack([saved_shared, [[2., 3.]]])
immediate.write(range(7, 11), extended)
assert immediate.state_tags[2][6 % state_size] == 6
assert immediate.swa_tags[2][6 % swa_size] == 6

# EOS: CPU consumes a prefix, returns accounting to actual appended tokens.
def commit_until_stop(candidate_output, eos=5):
    committed = []
    for token in candidate_output:
        committed.append(token)
        if token == eos:
            break
    return committed, 6 + len(committed)


assert commit_until_stop([3, 5]) == ([3, 5], 8)  # q2 fresh EOS
assert commit_until_stop([3, 5, 4, 0]) == ([3, 5], 8)  # q4 EOS in accepted prefix

# C++ ownership analogy: free IDs, not per-layer NumPy/GPU storage.
refs = {2: 1, 5: 1, 7: 1}
state_ref, info_slot = 1, 3
pool_addresses = [a.__array_interface__["data"][0] for a in (q4.swa, *[q4.ca[s] for s in sorted(set(kv_map))])]
cache_bytes_before_free = q4.ca[2].copy()
for block in block_table:
    refs[int(block)] -= 1
state_ref -= 1
info_slot = 0
assert all(v == 0 for v in refs.values()) and state_ref == 0 and info_slot == 0
np.testing.assert_array_equal(q4.ca[2], cache_bytes_before_free)
assert pool_addresses == [a.__array_interface__["data"][0] for a in (q4.swa, *[q4.ca[s] for s in sorted(set(kv_map))])]
pin_count = 2  # separate fork/clone-pin ownership example, not normal YoCo layer sharing
pin_count -= 1
assert pin_count == 1  # not reusable until remaining owner/unpin completes
pin_count -= 1
assert pin_count == 0

# Recompute preemption preserves committed IDs, resets cache/inflight/MTP and ignores stale result.
committed_ids = list(budget["committed_before"]) + [3, 0]
state = {"status": "RUNNING", "cache": 8, "inflight": 4, "drafts": [1, 2, 3], "process_cnt": 2}
state.update(status="WAITING", cache=0, inflight=0, drafts=[], process_cnt=0)
if state["status"] != "WAITING":  # mirrors selected stale-Decode-result guard
    state["cache"] += 4
assert state["cache"] == 0 and len(committed_ids) == 9 and not state["drafts"]

# Separate extended-input compact example. Source requires keep >= window+backtrack.
full_positions = np.arange(12)
keep_tokens = 6
assert keep_tokens >= window + backtrack
kept_positions = full_positions[-keep_tokens:]
assert list(kept_positions) == [6, 7, 8, 9, 10, 11] and len(full_positions) // 2 == 6
assert len(kept_positions) // 2 == 3  # using only kept rows for main KV would lose three groups

print("maps KV/index-K/topk:", kv_map, index_k_map, topk_map)
print("A_S_positions6_7:\n", saved_shared[6:8])
print("C2_raw_group3:", q2.raw_group[2, 3], "stored toy norm:", q2.ca[2][physical(3)])
print("SWA_L2_L3_pos6:", q2.swa[2, 0], q2.swa[3, 0])
print("q4_valid_cache, groups, physical_slots:", valid_length, valid_groups, valid_slots)
print("corrected_C2_raw_group4:", q4.raw_group[2, 4])
print("EOS_commit/cache:", commit_until_stop([3, 5, 4, 0]))
print("recompute_state:", state, "retained_token_count:", len(committed_ids))
print("PASS: topology/alias, layer-local SWA, C2 rollback/overwrite, prefill reuse/full KV, EOS accounting, ownership and stale-result guards; no model or GPU execution.")
