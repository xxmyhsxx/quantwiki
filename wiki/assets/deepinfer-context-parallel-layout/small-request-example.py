"""NumPy CPU arithmetic for pinned DeepInfer CP mirror/compact coordinates.

Continue A's six-token prefix and given Decode inputs. A12 is a separate given
extended-input/recompute branch, with legal keep6 >= window2+backtrack4.
No upstream/PyTorch/model, BF16/FP8/FP4/RoPE, actual collective, CUDA kernel,
graph/streams, device pointers, synchronization or performance is reproduced.
Concatenation stands for rank-order all-gather; row gather uses source OOB rules.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


assets = Path(__file__).resolve().parents[1]
with redirect_stdout(StringIO()):
    yoco = runpy.run_path(str(assets / "deepinfer-yoco-kv-lifecycle" / "small-request-example.py"))
budget = yoco["budget"]
prompt_ids = np.array(budget["committed_before"][:-1])
assert list(prompt_ids) == [4, 1, 0, 3, 1, 4]


def row_gather(x, indices):
    """Source gather_tl semantics: invalid rows are zero, not Python negative indexing."""
    indices = np.asarray(indices)
    out = np.zeros((len(indices), *x.shape[1:]), dtype=x.dtype)
    valid = (indices >= 0) & (indices < len(x))
    out[valid] = x[indices[valid]]
    return out


def mirror(qs, ks, cp=2, ratio=2):
    cu_q = np.r_[0, np.cumsum(qs)]
    sizes = [(q + 2 * cp - 1) // (2 * cp) for q in qs]
    cu_local = np.r_[0, np.cumsum([2 * p for p in sizes])]
    cu_keys = np.r_[0, np.cumsum([max(1, k // ratio) for k in ks])]
    maps, starts, ends = [], [], []
    for rank in range(cp):
        index, k_start, k_end = [], [], []
        for seq, (q, k, p) in enumerate(zip(qs, ks, sizes)):
            for block in (rank, 2 * cp - 1 - rank):
                for j in range(p):
                    local = p * block + j
                    valid = local < q
                    index.append(int(cu_q[seq] + local) if valid else -1)
                    k_start.append(cu_keys[seq])
                    k_end.append(cu_keys[seq] + ((k - q + local + 1) // ratio if valid else 0))
        maps.append(np.array(index))
        starts.append(np.array(k_start))
        ends.append(np.array(k_end))
    # Independently compute original-row -> rank-concatenated-row using block ownership.
    reverse = np.empty(sum(qs), dtype=int)
    for seq, (q, p) in enumerate(zip(qs, sizes)):
        for j in range(q):
            block, offset = divmod(j, p)
            half = int(block >= cp)
            owner = block if not half else 2 * cp - 1 - block
            reverse[cu_q[seq] + j] = owner * cu_local[-1] + cu_local[seq] + half * p + offset
    return maps, reverse, starts, ends


def compact_boundary(qs, ks, keeps, x, cp=2):
    full_maps, _, _, _ = mirror(qs, ks, cp)
    compact_maps, compact_reverse, compact_ks, compact_ke = mirror(keeps, ks, cp)
    cu_q, cu_c = np.r_[0, np.cumsum(qs)], np.r_[0, np.cumsum(keeps)]
    compact_rows = np.concatenate([np.arange(cu_q[i + 1] - keep, cu_q[i + 1]) for i, keep in enumerate(keeps)])
    original_to_compact = {int(g): i for i, g in enumerate(compact_rows)}
    contributions, reverse_entries = [], []
    for rank, mapping in enumerate(full_maps):
        local = []
        for local_row, original in enumerate(mapping):
            if original in original_to_compact:
                reverse_entries.append((original_to_compact[int(original)], rank, len(local)))
                local.append(local_row)
        contributions.append(local)
    pad = max(map(len, contributions))
    contribution_indices = [np.r_[local, [-1] * (pad - len(local))].astype(int) for local in contributions]
    gathered_reverse = np.empty(sum(keeps), dtype=int)
    for c, rank, ordinal in reverse_entries:
        gathered_reverse[c] = rank * pad + ordinal
    local_full = [row_gather(x, mapping) for mapping in full_maps]
    gathered = np.concatenate([row_gather(h, idx) for h, idx in zip(local_full, contribution_indices)])
    boundary_indices = [row_gather(gathered_reverse, mapping) for mapping in compact_maps]
    local_compact = [row_gather(gathered, idx) for idx in boundary_indices]
    expected_global = x[compact_rows]
    for result, mapping in zip(local_compact, compact_maps):
        valid = mapping >= 0
        np.testing.assert_array_equal(result[valid], row_gather(expected_global, mapping)[valid])
    restored = row_gather(np.concatenate(local_compact), compact_reverse)
    np.testing.assert_array_equal(restored, expected_global)
    return local_compact, compact_maps, contribution_indices, gathered_reverse, boundary_indices, compact_ks, compact_ke


maps, reverse, ks, ke = mirror([6], [6])
np.testing.assert_array_equal(maps, [[0, 1, -1, -1], [2, 3, 4, 5]])
np.testing.assert_array_equal(reverse, [0, 1, 4, 5, 6, 7])
np.testing.assert_array_equal(ke, [[0, 1, 0, 0], [1, 2, 2, 3]])
for q, k, cp in (([6], [6], 2), ([6, 3], [6, 3], 2), ([1, 5, 2], [3, 9, 2], 3), ([11], [15], 4)):
    m, inv, _, _ = mirror(q, k, cp)
    labels = np.arange(sum(q)) + 10
    np.testing.assert_array_equal(row_gather(np.concatenate([row_gather(labels, idx) for idx in m]), inv), labels)

# Local query/features; communication concatenation is NOT original token order.
x = yoco["saved_shared"][:6].copy()
local_x = [row_gather(x, mapping) for mapping in maps]
rank_concatenated = np.concatenate(local_x)
np.testing.assert_array_equal(row_gather(rank_concatenated, reverse), x)
assert not np.array_equal(rank_concatenated[:6], x)

# Given per-channel C2 scores, then normalize; both rank-local caches receive all groups.
scores = np.array([np.log([3., 1.]) if p % 2 else np.log([1., 3.]) for p in range(6)])
local_scores = [row_gather(scores, mapping) for mapping in maps]
restored_scores = row_gather(np.concatenate(local_scores), reverse)


def c2(score, latent):
    score, latent = score.reshape(-1, 2, 2), latent.reshape(-1, 2, 2)
    weight = np.exp(score - score.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)
    raw = (weight * latent).sum(axis=1)
    return raw / np.sqrt(np.mean(raw * raw, axis=1, keepdims=True))


ca = c2(restored_scores, row_gather(rank_concatenated, reverse))
np.testing.assert_allclose(ca, c2(scores, x))
replicas = [ca.copy(), ca.copy()]
assert not np.shares_memory(*replicas)
np.testing.assert_array_equal(*replicas)

# Toy attention to check query ownership/restoration against the full-row arithmetic.
# Given top-k scores, no real indexer/quantization/RoPE; sink logit0 contributes denominator only.
swa = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True))


def attend(position):
    n_ca = (position + 1) // 2
    selected = [] if n_ca == 0 else [int(np.argmax(np.array([3., 9., 7.])[:n_ca]))]
    keys = np.concatenate((swa[max(0, position - 1):position + 1], ca[selected]))
    logits = keys @ swa[position] / np.sqrt(2.)
    z = max(0., float(logits.max()))
    weights = np.exp(logits - z)
    return weights @ keys / (weights.sum() + np.exp(-z))


full_attention = np.stack([attend(p) for p in range(6)])
local_attention = []
for mapping in maps:
    local_attention.append(np.stack([attend(p) if p >= 0 else np.full(2, 123.) for p in mapping]))
np.testing.assert_allclose(row_gather(np.concatenate(local_attention), reverse), full_attention)

# Three index coordinates at query pos5, selected compressed group1.
group, block_table, block_size, window = 1, np.array([2, 5, 7]), 4, 2
prefill_index = window + 6 + group  # [oldSWA2 | currentSWA6 | compressed3]
cache_slot = int(block_table[group // 2] * 2 + group % 2)
assert group == 1 and prefill_index == 9 and cache_slot == 5
assert [window + p for p in (4, 5)] == [6, 7]

# Multi-request packed keys: C's ks is3, not a rank-local offset or a ring slot.
batch_maps, _, batch_ks, batch_ke = mirror([6, 3], [6, 3])
assert batch_ks[0][-2] == 3 and batch_ke[1][-1] == 4
# Short sequences reserve one key slot in the packed address layout, but have zero valid C2 keys.
_, _, short_ks, short_ke = mirror([1, 3], [1, 3])
assert short_ks[0][0] == short_ke[0][0] == 0 and short_ks[0][-2] == 1

# Chunked alternative of the same six-token Prefill: C2 pairs span rank ownership.
chunk_maps, _, _, _ = mirror([4], [4])
np.testing.assert_array_equal(chunk_maps, [[0, 3], [1, 2]])
assert 0 in chunk_maps[0] and 1 in chunk_maps[1]
tail_maps, _, _, tail_ke = mirror([1], [6])  # preceding chunk ended with old half at4
np.testing.assert_array_equal(tail_maps, [[0, -1], [-1, -1]])
assert tail_ke[0][0] == 3  # absolute pos5 ->3 keys, NOT floor(local_row0+1)/2

# Separate extended A12 recompute branch. Legal keep6 >= W2 + backtrack(N3+1).
extended_x = np.column_stack((np.arange(12) + 1, np.arange(12) % 3 + 1)).astype(float)
keep, backtrack = 6, 4
assert keep >= window + backtrack
compact = compact_boundary([12], [12], [keep], extended_x)
new_x, new_maps, contrib, gathered_reverse, boundary_index, new_ks, new_ke = compact
np.testing.assert_array_equal(contrib, [[3, 4, 5], [3, 4, 5]])
np.testing.assert_array_equal(gathered_reverse, [3, 4, 5, 0, 1, 2])
np.testing.assert_array_equal(boundary_index, [[3, 4, 0, 0], [5, 0, 1, 2]])
np.testing.assert_array_equal(new_ke, [[3, 4, 0, 0], [4, 5, 5, 6]])
np.testing.assert_array_equal(new_x[0][:2], extended_x[[6, 7]])
np.testing.assert_array_equal(new_x[1], extended_x[[8, 9, 10, 11]])
# Boundary padding may read row0 of contribution storage, which can be real data.
assert new_maps[0][2] == -1 and np.any(new_x[0][2] != 0)
# Same reordering applies to the token axis of mHC residual/mix tensors.
hc = np.stack((extended_x, extended_x + 100), axis=1)
compact_boundary([12], [12], [keep], hc)
# Full-source main KV still spans six groups; compact query count6 alone spans only three.
assert len(extended_x) // 2 == 6 and keep // 2 == 3

# Decode: full q2 metadata reaches each CP rank, with no mirror split.
decode_ids = np.array(budget["main_inputs"])
decode_positions = np.array([6, 7])
np.testing.assert_array_equal(decode_ids, [2, 3])
decode_views = [(decode_ids.copy(), decode_positions.copy()) for _ in range(2)]
for ids, pos in decode_views:
    np.testing.assert_array_equal(ids, [2, 3])
    np.testing.assert_array_equal(pos, [6, 7])
accepted, golden = 1, budget["final_id"]
assert golden == 0
draft_positions_by_rank = [6 + accepted + 1 + np.arange(3) for _ in range(2)]
np.testing.assert_array_equal(draft_positions_by_rank, [[8, 9, 10], [8, 9, 10]])

print("A_prefix_ids:", prompt_ids)
print("A6_mirror/reverse:", maps, reverse)
print("A6_C2_ks/ke:", ks, ke)
print("query5_group/prefill_index/cache_slot:", group, prefill_index, cache_slot)
print("A12_keep6_contributions/gathered_reverse:", contrib, gathered_reverse)
print("A12_keep6_boundary_indices/ke:", boundary_index, new_ke)
print("A12_rank0_feature_row_labels (valid first2, NOT position metadata):", new_x[0][:, 0] - 1)
print("A12_rank1_feature_row_labels:", new_x[1][:, 0] - 1)
print("Decode_ids/positions_each_rank:", decode_views)
print("PASS: mirror ownership/inverse/padding, replicated KV arithmetic, causal/index coordinates, chunk/history bounds, legal compact redistribution/mHC/padding, and Decode handoff; no distributed/device execution.")
