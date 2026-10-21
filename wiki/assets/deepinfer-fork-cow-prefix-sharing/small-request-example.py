"""CPU NumPy protocol examples for pinned DeepInfer fork/clone ownership.

Continue A at settled cache6/len7, before EOS; reuse prior teaching KV/state.
Block/state IDs and scale identity markers are given, not real allocations.
Float64 records serialize a toy layout, not V41 packing. Queued copies and
events model ordering only; no upstream/PyTorch, CUDA DMA/streams/graph,
concurrent scheduler, model, quantization or performance is executed.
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
parent_tokens = list(budget["committed_before"])
assert len(parent_tokens) == 7 and parent_tokens[-1] == 2 and budget["cache_before"] == 6
block_size, old_table, old_state = 4, [2, 5, 7], 3


class References:
    """Selected Blocks rules only; this object does not know GPU completion."""
    def __init__(self, owned):
        self.count = {i: 1 for i in owned}

    def allocate(self, item):
        assert item > 0 and self.count.get(item, 0) == 0
        self.count[item] = 1

    def pin(self, items):
        for item in items:
            assert item > 0 and self.count[item] > 0
            self.count[item] += 1

    def release(self, items):
        for item in reversed(items):
            assert item > 0 and self.count[item] > 0
            self.count[item] -= 1


def complete_prefix_plan(cached, table, new_block):
    # _schedule_decode: clone last computed block, even at an aligned boundary.
    n_computed = (cached + block_size - 1) // block_size
    assert n_computed > 0 and n_computed <= len(table)
    copies = [(table[n_computed - 1], new_block)]
    copies += [(b, 0) for b in table[n_computed:]]
    return table[:n_computed - 1] + [new_block], copies


def incomplete_prefill_plan(cached, total_len, table, new_blocks):
    # Branch starts with '_' as in the official benchmark; strip marker at admission.
    n_keep = cached // block_size
    required = (total_len + block_size - 1) // block_size  # new child's MTP/inflight empty
    assert len(new_blocks) == required - n_keep
    copies = [(table[n_keep], new_blocks[0])] if cached % block_size else []
    copies += [(b, 0) for b in table[n_keep + bool(cached % block_size):]]
    return table[:n_keep] + list(new_blocks), copies


# Supplied CPU payload: all main/index source streams, two C2 records per block.
# Last column marks scale identity; it is not a production quantization scale.
prefix = yoco["seeded_cache"]()
streams = [prefix.ca[s] for s in sorted(set(yoco["kv_map"]))]
streams += [prefix.index[s] for s in sorted(set(yoco["index_k_map"]))]
blocks = np.arange(16 * len(streams) * 2 * 3, dtype=np.float64).reshape(16, len(streams), 2, 3)
for group in range(3):  # valid prefix0..5
    physical = yoco["physical"](group)
    block, row = divmod(physical, block_size // 2)
    for stream, tensor in enumerate(streams):
        blocks[block, stream, row, :2] = tensor[physical]
        blocks[block, stream, row, 2] = 100 + stream
state_payload = np.concatenate([prefix.swa.ravel(), *[prefix.state[s].ravel() for s in sorted(prefix.state)]])
states = np.full((8, len(state_payload)), np.nan)
states[old_state] = state_payload
block_address, state_address = blocks.ctypes.data, states.ctypes.data
tail_snapshot, state_snapshot = blocks[5].copy(), states[3].copy()
zero_block_snapshot = blocks[0].copy()

# fork_seq copies CPU IDs, caps cache at len-1, pins the inherited table/state.
child_tokens = parent_tokens.copy()
child_tokens[-1] = 4  # given replace_last_token_id; only the uncomputed anchor changes
child_cache = min(6, len(child_tokens) - 1)
assert child_cache == 6 and parent_tokens[-1] == 2 and child_tokens[:-1] == parent_tokens[:-1]
child_mtp = {"drafts": [], "info_slot": 0}  # no parent proposal-pool ownership inherited
block_refs, state_refs = References(old_table), References([old_state])
trace = []


def record(stage):
    trace.append((stage, [block_refs.count.get(b, 0) for b in (2, 5, 7, 9)],
                  [state_refs.count.get(s, 0) for s in (3, 4)]))


record("parent_only")
block_refs.pin(old_table)
state_refs.pin([old_state])
record("fork_pins")
assert block_refs.count == {2: 2, 5: 2, 7: 2} and state_refs.count[3] == 2

# Admission detaches mutable regions. The fork's old pins remain until the copy event.
child_table, block_pairs = complete_prefix_plan(child_cache, old_table, 9)
state_pairs = [(3, 4)]
assert child_table == [2, 9] and block_pairs == [(5, 9), (7, 0)]
block_refs.allocate(9)
state_refs.allocate(4)
record("new_destinations_reserved")
assert block_refs.count[5] == 2  # clone planning did NOT add a third reference

# A may drop its own ownership; remaining fork pins still protect async sources.
# Source is settled here: there is no concurrent producer changing the snapshot.
block_refs.release(old_table)
state_refs.release([old_state])
record("parent_releases_own_refs")
assert block_refs.count[5] == 1 and state_refs.count[3] == 1
assert block_refs.count[2] == 1  # child's shared read-only prefix remains live

# An async call's return is not completion. Read the source only at modeled completion.
clone_event_done = False
assert not clone_event_done and block_refs.count[5] > 0
pending_state_unpins, pending_block_unpins = [], []
for source, destination in state_pairs:
    np.copyto(states[destination], states[source])
    pending_state_unpins.append(source)
for source, destination in block_pairs:
    if destination != 0:
        np.copyto(blocks[destination], blocks[source])
    pending_block_unpins.append(source)  # (7,0) releases a pin without copying into block0
clone_event_done = True
np.testing.assert_array_equal(blocks[9], tail_snapshot)
np.testing.assert_array_equal(states[4], state_snapshot)
np.testing.assert_array_equal(blocks[0], zero_block_snapshot)
record("clone_event_completed_before_unpin")
assert pending_block_unpins == [5, 7] and pending_state_unpins == [3]

# DeferredRelease waits for clone_done_evt, then maps unpin to the same free operation.
assert clone_event_done
state_refs.release(pending_state_unpins)
block_refs.release(pending_block_unpins)
record("deferred_unpins")
assert [block_refs.count[b] for b in (2, 5, 7, 9)] == [1, 0, 0, 1]
assert [state_refs.count[s] for s in (3, 4)] == [0, 1]

# Future branch write: group's second record is private, including scale bytes.
# This stands for a later completed group(6,7), not a real model/attention call.
blocks[9, :, 1] = -100.
states[4, 0] = -200.
np.testing.assert_array_equal(blocks[5], tail_snapshot)
np.testing.assert_array_equal(states[3], state_snapshot)
assert blocks.ctypes.data == block_address and states.ctypes.data == state_address

# Final child release frees its shared-prefix ownership and its private destinations.
block_refs.release(child_table)
state_refs.release([4])
record("child_releases")
assert all(v == 0 for v in block_refs.count.values()) and all(v == 0 for v in state_refs.count.values())

# Different admission paths, including alignment and an extra reserved old block.
assert complete_prefix_plan(8, old_table, 9) == ([2, 9], [(5, 9), (7, 0)])
assert incomplete_prefill_plan(6, 10, old_table, [9, 11]) == ([2, 9, 11], [(5, 9), (7, 0)])
assert incomplete_prefill_plan(8, 10, old_table, [9]) == ([2, 5, 9], [(7, 0)])
assert min(7, 7 - 1) == 6  # a fully computed final token is deliberately replayable as anchor
# An aborted fork before admission simply returns inherited pins, without fake clone destinations.
abort_refs = References(old_table)
abort_refs.pin(old_table)
abort_refs.release(old_table)
assert all(v == 1 for v in abort_refs.count.values())

# A C2 half-group is in state, not in the published compressed KV.
odd_prefix = yoco["seeded_cache"]()
odd_prefix.write([6])
half_group = odd_prefix.state[2][6 % yoco["state_size"]].copy()
cloned_half_group = half_group.copy()
np.testing.assert_array_equal(cloned_half_group, half_group)
assert odd_prefix.state_tags[2][6 % yoco["state_size"]] == 6

# Counterexample1: unpin at launch lets reuse overwrite the source before DMA reads it.
bad_refs = References([5])
bad_refs.pin([5])
bad_source, wanted = np.array([10., 20., 30.]), np.array([10., 20., 30.])
bad_refs.release([5])  # wrongly release fork pin before completion
bad_refs.release([5])  # parent ends
assert bad_refs.count[5] == 0
bad_refs.allocate(5)
bad_source.fill(-999.)  # another request now owns the same bytes
bad_destination = bad_source.copy()  # late modeled DMA reads corrupted snapshot
assert not np.array_equal(bad_destination, wanted)

# Counterexample2: pins stop reuse, but do not freeze a live producer's writes.
live_refs = References([3])
live_refs.pin([3])
producer_state = np.array([6., 7.])
fork_time_state = producer_state.copy()
producer_state[:] = [8., 9.]
late_clone = producer_state.copy()
assert live_refs.count[3] == 2 and not np.array_equal(late_clone, fork_time_state)

# Required ordering, not a CPU emulator of actual CUDA stream internals.
order = ["old_source_write", "clone_reads_source", "clone_event", "child_forward", "child_sample", "sample_event", "reuse_write"]
assert order.index("old_source_write") < order.index("clone_reads_source") < order.index("clone_event")
assert order.index("clone_event") < order.index("sample_event")
assert order.index("sample_event") < order.index("reuse_write")
clone_done, current_inference_done = True, False
assert clone_done and not current_inference_done  # copy event alone is not a whole-step fence

print("A/child_tokens:", parent_tokens, child_tokens)
print("block_pairs/state_pairs:", block_pairs, state_pairs)
print("child_table:", child_table)
print("refcounts (blocks2,5,7,9; states3,4):")
for row in trace:
    print(row)
print("aligned Decode / aligned Prefill:", complete_prefix_plan(8, old_table, 9), incomplete_prefill_plan(8, 10, old_table, [9]))
print("PASS: CPU fork IDs, clone plans/alignment, full payload/state/scale markers, refs/pending unpins, isolation, half-group and premature-release/live-producer counterexamples; no GPU execution.")
