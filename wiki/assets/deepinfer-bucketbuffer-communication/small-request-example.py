"""CPU teaching arithmetic and dependency witnesses for pinned DeepEP BucketBuffer.

Continue A=[4,1,0,3,1,4], CP=2 mirror; FP32 projected rows are given values.
No PyTorch/upstream imports, CUDA/CE/event/GIN/stream/allocator simulation,
network, model, graph, quality or timing measurement. DAG nodes express only
required ordering; they do not validate the CUDA memory model or hardware.
"""

import numpy as np


prompt_ids = [4, 1, 0, 3, 1, 4]
maps = [np.array([0, 1, -1, -1]), np.array([2, 3, 4, 5])]
reverse = np.array([0, 1, 4, 5, 6, 7])
z = np.array([[j + 1, 10 * (j + 1)] for j in range(6)], dtype=np.float32)
sources = []
for mapping in maps:
    local = np.zeros((4, 2), dtype=np.float32)
    valid = mapping >= 0
    local[valid] = z[mapping[valid]]
    sources.append(local)


class Arena:
    """Views/offset arithmetic only; no registration or implicit synchronization."""

    def __init__(self):
        # Real native allocation is a multiple of 2 MiB. Keep only used bytes here.
        self.storage = np.full(128, 0xFF, dtype=np.uint8)
        self.offset = 0

    def enter(self):
        self.offset = 0

    def allocate(self, shape):
        size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        start = self.offset
        self.offset += (size + 63) // 64 * 64
        assert self.offset <= self.storage.size
        return self.storage[start:start + size].view(np.float32).reshape(shape)


arenas = [Arena(), Arena()]
for arena in arenas:
    arena.enter()
projected = [arena.allocate((2, 4, 2)) for arena in arenas]
swa = [arena.allocate((2, 4, 2)) for arena in arenas]
assert sources[0].nbytes == 32 and projected[0].nbytes == 64
assert all(arena.offset == 128 for arena in arenas)
assert not np.shares_memory(projected[0], swa[0])
assert not np.shares_memory(projected[0], projected[1])
# Read before the communication completion boundary can observe old/uninitialized bytes.
assert not np.isfinite(projected[0]).all()

# Pure NVLink external-source arithmetic: source r goes into shard r at every dst.
for rank, src in enumerate(sources):
    for dst in projected:
        dst[rank] = src
expected = np.concatenate(sources)
for dst in projected:
    np.testing.assert_array_equal(dst.reshape(8, 2), expected)
    np.testing.assert_array_equal(dst.reshape(8, 2)[reverse], z)

# Registered SWA output is already in the local shard; only peer copies are needed.
for rank, dst in enumerate(swa):
    dst[rank] = sources[rank] * 2  # Given teaching SWA transform, not model norm/RoPE.
for rank in range(2):
    swa[1 - rank][rank] = swa[rank][rank]
independent_outputs = [dst.reshape(8, 2)[reverse].copy() for dst in swa]
np.testing.assert_array_equal(independent_outputs[0], z * 2)

# Offset reset alone changes no bytes; a later write at offset0 changes old aliases.
old_alias = projected[0].reshape(8, 2)
saved = old_alias.copy()
arenas[0].enter()
new_region = arenas[0].allocate((2, 4, 2))
assert np.shares_memory(new_region, old_alias)
np.testing.assert_array_equal(old_alias, saved)
new_region[:] = -7
assert np.all(old_alias == -7)
assert not np.array_equal(old_alias, saved)
np.testing.assert_array_equal(independent_outputs[0], z * 2)

# Keeping a source reference does not freeze its values until CE reads it.
retained_source = sources[0]
source_snapshot = retained_source.copy()
retained_source[:] = 99
late_ce_read = retained_source.copy()
assert np.all(late_ce_read == 99) and not np.array_equal(late_ce_read, source_snapshot)


class DAG:
    """Required edges, not real streams, execution times, events or kernel internals."""

    def __init__(self):
        self.parents = {}

    def add(self, node, *parents):
        assert node not in self.parents
        assert all(p in self.parents for p in parents)
        self.parents[node] = set(parents)
        return node

    def before(self, first, second):
        todo = list(self.parents[second])
        seen = set()
        while todo:
            current = todo.pop()
            if current == first:
                return True
            if current not in seen:
                seen.add(current)
                todo.extend(self.parents[current])
        return False

    def order(self, defer=()):
        done, result = set(), []
        while len(done) < len(self.parents):
            ready = [n for n, ps in self.parents.items() if n not in done and ps <= done]
            assert ready, "cycle"
            # Prefer all available nondeferred nodes to construct a late-reader witness.
            node = next((n for n in ready if n not in defer), ready[0])
            result.append(node)
            done.add(node)
        return result


g = DAG()
produce = [g.add(f"C{r}:produceP") for r in range(2)]
ready_p = [g.add(f"T{r}:wait-producerP", produce[r]) for r in range(2)]
enter_p = g.add("AG(P):all-ranks-arrived", *ready_p)
copy_p = [g.add(f"T{r}:pushP", enter_p) for r in range(2)]
event_p = [g.add(f"T{r}:exitP+eventP", *copy_p) for r in range(2)]
produce_s = [g.add(f"C{r}:Q+produceS", produce[r]) for r in range(2)]
ready_s = [g.add(f"T{r}:wait-producerS", event_p[r], produce_s[r]) for r in range(2)]
enter_s = g.add("AG(S):all-ranks-arrived", *ready_s)
copy_s = [g.add(f"T{r}:pushS", enter_s) for r in range(2)]
event_s = [g.add(f"T{r}:exitS+eventS", *copy_s) for r in range(2)]
q_b = [g.add(f"C{r}:Q_B", produce_s[r]) for r in range(2)]
wait_p = [g.add(f"C{r}:waitP", q_b[r], event_p[r]) for r in range(2)]
consume_p = [g.add(f"C{r}:compress-readP", wait_p[r]) for r in range(2)]
wait_s = [g.add(f"C{r}:waitS", consume_p[r], event_s[r]) for r in range(2)]
consume_s = [g.add(f"C{r}:gatherS-to-independent-output", wait_s[r]) for r in range(2)]
# Next session does not add synchronization itself. Actual reuse is ordered by C/T.
next_ready = [g.add(f"T{r}:next-wait-C", consume_s[r], event_s[r]) for r in range(2)]
next_entry = g.add("next-AG:all-ranks-arrived", *next_ready)
overwrite = [g.add(f"T{r}:next-overwrite-P", next_entry) for r in range(2)]
for r in range(2):
    assert g.before(produce[r], copy_p[r])
    assert g.before(event_p[r], consume_p[r])
    # Neither direction is required: overlap is permitted, not measured.
    assert not g.before(event_p[r], q_b[r]) and not g.before(q_b[r], event_p[r])
    assert not g.before(copy_s[r], consume_p[r]) and not g.before(consume_p[r], copy_s[r])
    for other in range(2):
        # Arrival protocol protects even a slower consumer on the peer rank.
        assert g.before(consume_p[r], overwrite[other])
        assert g.before(consume_s[r], overwrite[other])
g.order()  # Verify the graph remains acyclic despite waits in both directions.


def cross_stream_witness(join_reader):
    graph = DAG()
    event = graph.add("communication-E")
    c_read = graph.add("C:wait-E+consume", event)
    d_wait = graph.add("D:wait-E", event)
    d_read = graph.add("D:read-alias", d_wait)
    next_write = graph.add("C/T:next-overwrite", c_read, *([d_read] if join_reader else []))
    schedule = graph.order(defer={d_wait, d_read})
    value, observed = 1, None
    for node in schedule:
        if node == next_write:
            value = 2
        if node == d_read:
            observed = value
    return graph, schedule, observed


unsafe, unsafe_schedule, wrong = cross_stream_witness(False)
assert not unsafe.before("D:read-alias", "C/T:next-overwrite") and wrong == 2
safe, safe_schedule, correct = cross_stream_witness(True)
assert safe.before("D:read-alias", "C/T:next-overwrite") and correct == 1

print("A_ids:", prompt_ids)
print("rank-local projected sources:", [x.tolist() for x in (source_snapshot, sources[1])])
print("P gathered rank order:", expected.tolist())
print("reverse restored:", expected[reverse].tolist())
print("session regions: P offset0/64B, S offset64/64B; next P aliases old P")
print("late alias value:", old_alias[0].tolist(), "independent SWA:", independent_outputs[0][0].tolist())
print("cross-stream unsafe order:", unsafe_schedule, "read=", wrong)
print("cross-stream joined order:", safe_schedule, "read=", correct)
print("PASS: byte layout/rank shards/reverse/independent output, required producer-comm-consumer-reuse edges, permitted overlap and late-read/source-mutation/cross-stream counterexamples; CPU teaching only.")
