"""CPU teaching for pinned SM100 Mega MoE ring ownership and required ordering.

Reuse A5 and the preceding four-rank example. Artificial B=2/R=2/D=4/F=2,
BN=2/BK=1 make three blocks wrap; these are NOT valid SM100 launch dimensions.
The hand schedule below is not the native scheduler or a CUDA memory-model,
TMA/UMMA/TMEM/barrier/stream/graph/network simulator; logical accumulator
snapshots do not model the native two-stage TMEM capacity. Arithmetic stays FP64.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               "deepinfer-parallel-group-handoff" / "small-request-example.py"))

B, R, D, F, BN, BK = 2, 2, 4, 2, 2, 1
N1, N2 = 2 * F // BN, D // BN
assert (N1, N2) == (2, 2)
labels = [0, 2, 1, 3, 4, 5]  # Given source order, not an atomic-arrival guarantee.


def fails(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("expected the missing dependency to block this action")


class Ring:
    def __init__(self, logical):
        self.logical = logical
        self.x = np.full((R, B, D), np.nan)
        self.weight = np.full((R, B), np.nan)
        self.h = np.full((R, B, F), np.nan)
        self.l1_full = np.zeros(R, dtype=int)
        self.l1_empty = np.zeros(R, dtype=int)
        self.l2_empty = np.zeros(R, dtype=int)
        self.mask = np.zeros(R, dtype=int)
        self.meta = {}  # Full logical pool indices, not ring indices.
        self.ring_meta = {}  # Deliberately incorrect alternative for the counterexample.
        self.blocks = {}
        self.channel_block = np.full((R, F), -1, dtype=int)
        self.finished_l1 = set()
        self.accumulators = {}  # Independent logical stand-in for protected TMEM results.
        self.consumed_k = {}
        self.finished_l2 = set()
        self.combine = {}  # Does not alias either ring.
        self.trace = []
        for p in labels:
            source, row = (0, p) if p < 2 else (1, p - 2)
            item = prior["prefill_rows"][source][row]
            chosen, weights = prior["selections"][source, row]
            slot = list(chosen).index(logical)
            self.blocks[len(self.blocks)] = (source, row, slot, float(weights[slot]), item)

    def can_pull(self, block):
        r, g = block % R, block // R
        return self.l1_empty[r] >= g * N1

    def pull(self, block):
        assert self.can_pull(block)
        r, g = block % R, block // R
        for j in range(B):
            source, row, slot, weight, item = self.blocks[block * B + j]
            self.x[r, j] = item["x"]
            self.weight[r, j] = weight
            self.meta[block * B + j] = (source, row, slot)
            self.ring_meta[r, j] = (source, row, slot)
            # All teaching blocks are full; source kernel pads a short tail's count.
            self.l1_full[r] += 1
        assert self.l1_full[r] == (g + 1) * B
        self.trace.append(f"pull b{block}->r{r}/g{g}")

    def can_write_l2(self, block):
        return self.l2_empty[block % R] == (block // R) * N2

    def finish_l1_n(self, block, n):
        r, g = block % R, block // R
        assert self.l1_full[r] == (g + 1) * B
        assert self.can_write_l2(block)
        assert (block, n) not in self.finished_l1
        # One toy N block supplies one SwiGLU channel (gate/up pairing).
        w1 = prior["w1"][self.logical]
        gate = np.minimum(self.x[r] @ w1[n], 2.)
        up = np.clip(self.x[r] @ w1[F + n], -2., 2.)
        self.h[r, :, n] = gate / (1 + np.exp(-gate)) * up * self.weight[r]
        self.channel_block[r, n] = block
        # Represents data/weight stores completing before release publication.
        self.mask[r] ^= 1 << n
        self.l1_empty[r] += 1
        self.finished_l1.add((block, n))
        self.trace.append(f"L1 b{block}/N{n}: mask={self.mask[r]:02b}, empty1={self.l1_empty[r]}")

    def k_ready(self, block, k):
        expected_bit = 1 if (block // R) % 2 == 0 else 0
        return (self.mask[block % R] >> k) & 1 == expected_bit

    def begin_l2_n(self, block, n):
        assert (block, n) not in self.accumulators
        self.accumulators[block, n] = np.zeros((B, BN))
        self.consumed_k[block, n] = set()

    def consume_k(self, block, n, k):
        assert self.k_ready(block, k)
        assert self.channel_block[block % R, k] == block
        assert k not in self.consumed_k[block, n]
        self.accumulators[block, n] += (
            self.h[block % R, :, k, None] * prior["w2"][self.logical][n * BN:(n + 1) * BN, k])
        self.consumed_k[block, n].add(k)

    def finish_l2_n(self, block, n):
        assert self.consumed_k[block, n] == set(range(F))
        assert (block, n) not in self.finished_l2
        self.finished_l2.add((block, n))
        # Data has been consumed; result is in protected accumulator, not written back yet.
        self.l2_empty[block % R] += 1
        self.trace.append(f"L2 consumed b{block}/N{n}: empty2={self.l2_empty[block % R]}")

    def writeback(self, block, n):
        assert (block, n) in self.finished_l2
        for j in range(B):
            key = self.meta[block * B + j]
            if key not in self.combine:
                self.combine[key] = np.full(D, np.nan)
            self.combine[key][n * BN:(n + 1) * BN] = self.accumulators[block, n][j]
        self.trace.append(f"writeback b{block}/N{n}")

    def complete_l2(self, block):
        for n in range(N2):
            self.begin_l2_n(block, n)
            for k in range(F):
                self.consume_k(block, n, k)
            self.finish_l2_n(block, n)
            self.writeback(block, n)

    def cleanup(self):
        assert len(self.finished_l2) == 3 * N2
        assert all(np.isfinite(v).all() for v in self.combine.values())
        for array in (self.l1_full, self.l1_empty, self.l2_empty, self.mask):
            array[:] = 0
        self.trace.append("cleanup counters; combine payload retained")


owners = {}
for logical in (1, 3):
    ring = Ring(logical)
    owners[logical] = ring
    ring.pull(0)
    ring.finish_l1_n(0, 0)
    assert ring.k_ready(0, 0) and not ring.k_ready(0, 1)
    ring.begin_l2_n(0, 0)
    ring.consume_k(0, 0, 0)  # K0 can start before K1's L1 producer has finished.
    fails(lambda: ring.consume_k(0, 0, 1))
    fails(lambda: ring.pull(2))  # Only one L1 N task has released r0.
    # Parity alone is insufficient if arbitrary generations could overtake progress.
    assert ring.k_ready(4, 0) and not ring.can_pull(4)
    ring.finish_l1_n(0, 1)
    ring.consume_k(0, 0, 1)
    ring.finish_l2_n(0, 0)  # One N output tile consumed; one still needs old L2.
    ring.pull(1)
    for n in range(N1):
        ring.finish_l1_n(1, n)
    ring.pull(2)  # L1 slot reused while old L2 remains protected.
    assert ring.l1_full[0] == 4 and ring.l1_full[0] != 2
    fails(lambda: ring.finish_l1_n(2, 0))
    ring.begin_l2_n(0, 1)
    for k in range(F):
        ring.consume_k(0, 1, k)
    ring.finish_l2_n(0, 1)
    assert ring.can_write_l2(2) and not ring.combine
    ring.finish_l1_n(2, 0)  # Reuses L2 before b0 final writeback; old result is in TMEM stand-in.
    assert ring.mask[0] == 0b10 and ring.k_ready(2, 0) and not ring.k_ready(2, 1)
    assert ring.meta[0] != ring.ring_meta[0, 0]  # Full metadata still names old b0 token.
    for n in range(N2):
        ring.writeback(0, n)
    ring.finish_l1_n(2, 1)
    assert ring.mask[0] == 0 and all(ring.k_ready(2, k) for k in range(F))
    ring.complete_l2(1)
    ring.complete_l2(2)
    assert list(ring.l1_empty) == [4, 2] and list(ring.l2_empty) == [4, 2]
    # Compare every output to the inherited fixed-expert arithmetic, despite wrap/reordering.
    for source, row, slot, weight, item in ring.blocks.values():
        expected = prior["expert"](item["x"], prior["w1"][logical], prior["w2"][logical], weight)[-1]
        np.testing.assert_allclose(ring.combine[source, row, slot], expected, atol=1e-13)

# Launch tags belong to the recipient, not necessarily the expert owner's local grid ID.
recipient_tag, owner3_tag = 42, 901
ready = {1: 0, 3: 0}
ready[1] = recipient_tag
assert not all(ready[e] == recipient_tag for e in (1, 3))
ready[3] = recipient_tag  # Owner3 echoes rank1's cached tag, not owner3_tag.
assert ready[3] != owner3_tag
assert all(ready[e] == recipient_tag for e in (1, 3))
for ring in owners.values():
    ring.cleanup()  # Can overlap source combine; does not clear combine payload.
result = (owners[1].combine[1, 3, 0] + owners[3].combine[1, 3, 1] + prior["shared"](prior["x"]))
np.testing.assert_allclose(result, prior["out"][1][3], atol=1e-13)
assert all(np.all(a == 0) for ring in owners.values()
           for a in (ring.l1_full, ring.l1_empty, ring.l2_empty, ring.mask))
next_tag = 77  # Given value; actual grid IDs need not be consecutive.
assert all(value != next_tag for value in ready.values())
assert all(value > 0 for value in ready.values())  # A nonzero predicate would falsely accept stale work.

# Short-tail ready count is padded, without making a fake real token.
real_tail_tokens = 1
tail_increments = [B - 0]  # Last real token fills the rest of this 2-row block's count.
assert sum(tail_increments) == B and real_tail_tokens == 1

# Required scheduler relation: issued producers are distinct from completed data.
issued_l1 = set()
required_l1 = {(0, 0), (0, 1)}
assert not required_l1 <= issued_l1
blocked_workers = ["L2 waiting for unissued L1", "L2 waiting for unissued L1"]
assert len(blocked_workers) == 2  # Both workers waiting leaves no producer in this deliberately bad schedule.
issued_l1 |= required_l1
assert required_l1 <= issued_l1  # Native warmup/claim guards ensure issuance; masks still govern readiness.
slot_released = False
claimed_tasks = 0
if slot_released:
    claimed_tasks += 1
assert claimed_tasks == 0  # Do not advance the global queue before schedule-slot release.

np.set_printoptions(precision=6, suppress=True)
print("toy only: B/R/D/F/BN/BK=", (B, R, D, F, BN, BK))
print("blocks:", [labels[i:i+B] for i in range(0, len(labels), B)])
print("owner1 schedule:")
for item in owners[1].trace:
    print(" ", item)
print("A5 source1/row3 output:", result)
print("recipient/owner3/next tags:", recipient_tag, owner3_tag, next_tag, "; retained ready:", ready)
print("PASS: independent rings, cumulative/full and release counts, partial-K/parity, protected old accumulators/full metadata, source return, cleanup/retained output, stale launch tags and issuance witnesses; CPU teaching only.")
