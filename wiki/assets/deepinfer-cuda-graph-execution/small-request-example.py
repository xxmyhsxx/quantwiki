"""NumPy CPU exercises for pinned DeepInfer graph buffer protocols.

Revisit A before EOS, continuing the dynamic-budget non-EOS branch.
No torch/upstream imports, graph capture/replay, GPU streams, DMA, real cache,
model forward, sampling/RNG, packed weights or performance are reproduced.
Python callables below only illustrate references to fixed arrays; real replay
does not execute those Python functions. Extra B/C controls are given values.
"""

from bisect import bisect_left
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


assets = Path(__file__).resolve().parents[1]
with redirect_stdout(StringIO()):
    budget = runpy.run_path(str(assets / "deepinfer-dynamic-draft-budget" / "small-request-example.py"))
    migration = runpy.run_path(str(assets / "deepinfer-eplb-expert-migration" / "small-token-example.py"))


def buckets(max_size, interval=8):
    interval = min(interval, max_size)
    sizes, size = [], 1
    while size < interval:
        sizes.append(size)
        size *= 2
    return sizes + list(range(interval, max_size, interval)) + [max_size]


def choose(sizes, live):
    i = bisect_left(sizes, live)
    if i == len(sizes):
        raise ValueError("exceeds captured maximum")
    return sizes[i]


def address(a):
    return a.__array_interface__["data"][0]


nextn, max_requests = 3, 4
main_sizes, draft_sizes = buckets(16), buckets(4)
assert main_sizes == [1, 2, 4, 8, 16] and draft_sizes == [1, 2, 4]
graph_rows = choose(main_sizes, budget["total_q"])
assert graph_rows == 8
try:
    choose(main_sizes, 17)
    raise AssertionError("must reject overflow")
except ValueError:
    pass

# Under ZOS the separate metadata objects hold views of the same CUDA storage.
# These CPU arrays exercise that alias pattern, not device memory semantics.
full = {name: np.full(16, -9, dtype=np.int32) for name in ("ids", "positions", "query_indices")}
full["valid"] = np.zeros(16, dtype=bool)
source = {k: v[:graph_rows] for k, v in full.items()}
device = {k: v[:graph_rows] for k, v in full.items()}
fixed_addresses = {k: address(v) for k, v in full.items()}
q = np.concatenate((budget["gpu_q"], np.ones(graph_rows - budget["total_q"], dtype=int)))
k = np.concatenate((budget["corrected_k"], np.ones(3, dtype=int)))
inclusive_q = np.cumsum(q)
np.testing.assert_array_equal(q, [2, 3, 1, 1, 1])
np.testing.assert_array_equal(inclusive_q, [2, 5, 6, 7, 8])

# Previous GPU request order B,A. Given B anchor/drafts: 4/[1,0,2].
prev_sampled = np.array([4, budget["golden"]])
prev_drafts = np.stack(([1, 0, 2], budget["drafts"]))
remap = np.array([1, 0, -1, -1, -1])
for seq, (sq, sk, old_row) in enumerate(zip(q, k, remap)):
    start = 0 if seq == 0 else inclusive_q[seq - 1]
    end = inclusive_q[seq]
    is_padding = seq >= 2
    source["positions"][start:end] = np.arange(sk - sq, sk)
    source["valid"][start:end] = not is_padding
    source["query_indices"][start:end] = 998244353 if is_padding else seq
    source["ids"][start:end] = (np.r_[prev_sampled[old_row], prev_drafts[old_row]][:sq]
                                       if old_row >= 0 else 0)
np.testing.assert_array_equal(device["ids"], [2, 3, 4, 1, 0, 0, 0, 0])
np.testing.assert_array_equal(device["positions"], [6, 7, 19, 20, 21, 0, 0, 0])
np.testing.assert_array_equal(device["query_indices"], [0, 0, 1, 1, 1, 998244353, 998244353, 998244353])
np.testing.assert_array_equal(device["valid"], [True] * 5 + [False] * 3)
primary_positions = device["positions"].copy()
assert all(np.shares_memory(source[key], device[key]) for key in full)
assert fixed_addresses == {key: address(value) for key, value in full.items()}

# Non-ZOS uses different host/device buffers: the recorded copy must run first.
host_ids = source["ids"].copy()
separate_device_ids = np.full_like(host_ids, -1)
assert not np.shares_memory(host_ids, separate_device_ids)
assert separate_device_ids[0] == -1
np.copyto(separate_device_ids, host_ids)  # analogue of recorded recursive_copy_
np.testing.assert_array_equal(separate_device_ids, device["ids"])

# Ratio rows retain the stride of the maximum allocation, even in a smaller bucket.
stacked = np.zeros((2, 16, 2), dtype=np.int32)
ratio_views = [stacked[i, :8] for i in range(2)]
assert (address(ratio_views[1]) - address(ratio_views[0])) // stacked.itemsize == 32
assert ratio_views[0].size == 16  # This is NOT the inter-ratio stride.

# DFlash graph captures maximum-main metadata; all selected buckets share its prefix.
first_rows = np.array([0, 2])
last_valid = np.array([budget["current_accepted"], 0])  # Given B accepts no draft.
golden_now = np.array([budget["final_id"], 2])
assert choose(draft_sizes, 2) == 2
accepted_positions = full["positions"][first_rows] + last_valid
draft_positions = accepted_positions[:, None] + 1 + np.arange(nextn)
np.testing.assert_array_equal(draft_positions, [[8, 9, 10], [20, 21, 22]])
old_cpu_first_rows = np.r_[0, np.cumsum(budget["cpu_q"])[:-1]]
assert full["positions"][old_cpu_first_rows[1]] == 20  # wrong B anchor, true anchor19

# Separate packing variant adds fresh C at row5/pos30, total live rows6 => main8,
# requests3 => DFlash4. A/B's starting state is unchanged; this is not a later A step.
full["positions"][5] = 30
full["ids"][5] = 1
full["valid"][5] = True
full["query_indices"][5] = 2
defaults = {"ftp": -1, "accepted": 0, "golden": 99, "sample_position": 0,
            "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": 0, "write_slot": 0}
live = {"ftp": [0, 2, 5], "accepted": [1, 0, 0], "golden": [0, 2, 1],
        "sample_position": [6, 19, 30], "temperature": [.7, .9, 1.0],
        "top_p": [.9, 1., 1.], "top_k": [-1, -1, -1],
        "seed": [123, 456, 789], "write_slot": [3, 4, 5]}
draft_bucket = choose(draft_sizes, 3)
fixed_draft = {key: np.full(draft_bucket, default) for key, default in defaults.items()}
draft_addresses = {key: address(value) for key, value in fixed_draft.items()}
for key, default in defaults.items():
    fixed_draft[key][:3] = live[key]
    fixed_draft[key][3:] = default  # all nine fields copied, including safe tail
is_live = fixed_draft["ftp"] >= 0
safe_rows = np.maximum(fixed_draft["ftp"], 0)
ap = full["positions"][safe_rows] + fixed_draft["accepted"]
padded_positions = np.where(is_live[:, None], ap[:, None] + 1 + np.arange(nextn), 0)
np.testing.assert_array_equal(padded_positions, [[8, 9, 10], [20, 21, 22], [31, 32, 33], [0, 0, 0]])
assert fixed_draft["write_slot"][-1] == 0 and fixed_draft["ftp"][-1] == -1
assert draft_addresses == {key: address(value) for key, value in fixed_draft.items()}
sample_positions = fixed_draft["sample_position"][:3, None] + fixed_draft["accepted"][:3, None] + np.arange(1, 4)
np.testing.assert_array_equal(sample_positions[0], [8, 9, 10])

# Stable graph output views are reused, not immutable per-step snapshots.
output = np.zeros((16, 4))
output_view = output[:8]
output_view.fill(1)  # placeholder values, no model forward is claimed
saved_snapshot = output_view.copy()
output[:4].fill(2)
assert output_view[0, 0] == 2 and saved_snapshot[0, 0] == 1

# Fixed-reference analogy for a captured gate and packed-weight pointers.
# Reuse the prior FP64 expert payloads; SF arrays are identity markers only.
logical, count = migration["inverse_map"](migration["old_labels"])
physical = migration["old_labels"].copy()
payload = [w.copy() for w in migration["snapshot"]]
refs = [physical, logical, count, *payload]
addresses_before = [address(a) for a in refs]


def fixed_reference_gate(map_ref=logical, count_ref=count, weights_ref=payload):
    slots = migration["route"](migration["selected"], map_ref, count_ref)
    m = migration["moe"]
    result = sum(m["expert"](migration["x"], weights_ref[0][p], weights_ref[1][p], rw)[-1]
                 for p, rw in zip(slots, migration["route_weights"])) + m["shared"]
    return slots, result


old_route, old_result = fixed_reference_gate()
replacement_map = migration["new_logical"].copy()
np.testing.assert_array_equal(fixed_reference_gate()[0], [1, 3])  # separate new array changes no old reference
for target, new_data in zip(payload, migration["weights"]):
    np.copyto(target, new_data)  # after migration/waits in real code
np.copyto(physical, migration["new_physical"])
np.copyto(logical, replacement_map)
np.copyto(count, migration["new_count"])
new_route, new_result = fixed_reference_gate()
np.testing.assert_array_equal(new_route, [1, 0])
np.testing.assert_allclose(new_result, old_result)
assert addresses_before == [address(a) for a in refs]

print("main_buckets, DFlash_buckets:", main_sizes, draft_sizes)
print("main_q, inclusive_q:", q, inclusive_q)
print("main_A_B_ids, positions:", host_ids, primary_positions)
print("DFlash_A_B_positions:\n", draft_positions)
print("DFlash_three_live_plus_padding:\n", padded_positions)
print("EPLB_old_new_physical_routes:", old_route, new_route)
print("A_MoE_output:", np.round(new_result, 6))
print("PASS: bucket/padding, ZOS packing/remap, alias/stride, DFlash controls, output reuse and fixed-reference EPLB arithmetic; no CUDA execution.")
