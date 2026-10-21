"""CPU teaching: shared task issuance, packed scale coordinates and host budgets.

Reuse A5's FP64 MoE result. The separate D=256 layout probe uses prescribed
representable FP8 values, not a quantized run of A5. Resource arithmetic mirrors
the pinned host heuristic; no PyTorch, GPU, native scheduler, timing or CUDA
memory-model simulation is performed.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import struct

import numpy as np


with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               "deepinfer-parallel-group-handoff" / "small-request-example.py"))


def ceil_div(a, b):
    return (a + b - 1) // b


def align(a, b=1024):
    return ceil_div(a, b) * b


def shared_order(tokens, bm=16, hidden=256, bn=128, sms=8):
    # Count CTA pairs, not individual N tiles; sms=8 is a teaching parameter.
    pairs = ceil_div(tokens, bm) * (hidden // bn // 2)
    early = pairs <= sms // 2
    order = ["shared1"] + (["shared2"] if early else [])
    order += ["fetch_recv_count", "routed"]
    order += [] if early else ["shared2"]
    return pairs, early, order


assert shared_order(4) == (1, True, ["shared1", "shared2", "fetch_recv_count", "routed"])
assert shared_order(64)[1]
assert shared_order(65) == (5, False, ["shared1", "fetch_recv_count", "routed", "shared2"])
# Publishing shared2 does not remove its dependency on ALL shared1 N blocks.
shared_width, bn = 256, 128
expected_shared_count = shared_width // bn * 2
assert expected_shared_count == 4
assert 1 != expected_shared_count
assert 4 == expected_shared_count


def sf_row(token, bm):
    t = token % bm
    return token // bm * align(bm, 128) + (t & ~127) + (t & 31) * 4 + ((t >> 5) & 3)


def pack4(exponents):
    return sum(int(e) << (8 * i) for i, e in enumerate(exponents))


def unpack4(word):
    return np.array([(int(word) >> (8 * i)) & 255 for i in range(4)])


# source row3 is A5. Separate coordinate probe: D256, eight 32-channel SFs,
# two packed words. Values/scales are prescribed, not measured model activations.
bm, ring_blocks, hidden = 16, 2, 256
sf_rows = ring_blocks * align(bm, 128)
exponents = np.arange(125, 133)
source_sf = np.zeros((4, hidden // 128), dtype=np.uint32)
source_sf[3] = [pack4(exponents[:4]), pack4(exponents[4:])]
q = np.repeat(np.arange(1., 9.), 32)  # Exactly representable E4M3 values.
scales = np.repeat(2. ** (exponents - 127), 32)
decoded = q * scales
assert source_sf[3].tolist() == [0x807f7e7d, 0x84838281]
sf_ring_flat = np.zeros(sf_rows * hidden // 128, dtype=np.uint32)
# Artificial ring block1 / row1, chosen only to expose different row coordinates.
ring_block, token_in_block = 1, 1
data_row = ring_block * bm + token_in_block
dest_sf_row = ring_block * align(bm, 128) + sf_row(token_in_block, bm)
assert (data_row, dest_sf_row) == (17, 132)
for word in range(hidden // 128):
    sf_ring_flat[word * sf_rows + dest_sf_row] = source_sf[3, word]
received = np.concatenate([unpack4(sf_ring_flat[word * sf_rows + dest_sf_row])
                           for word in range(hidden // 128)])
np.testing.assert_array_equal(received, exponents)
np.testing.assert_array_equal(q * np.repeat(2. ** (received - 127), 32), decoded)
# A mistaken data-row address silently selects unrelated scale bytes.
assert sf_ring_flat[data_row] != source_sf[3, 0]
# Shared uses source token row3, transformed to12, rather than expert ring row132.
assert sf_row(3, bm) == 12
assert sf_row(16, bm) == 128
assert len({sf_row(t, bm) for t in range(32)}) == 32


def ue8m0_exp(amax):
    # FP32 branch of common/math.cuh:get_ue8m0_sf_exp<E4M3>.
    bits = struct.unpack("<I", struct.pack("<f", float(amax)))[0]
    return max((bits + ((1 << 23) - 1) - (0x60 << 16)) >> 23, 113) - 8


assert ue8m0_exp(0) == 105
assert ue8m0_exp(448) == 127
assert ue8m0_exp(449) == 128
assert ue8m0_exp(896) == 128
# Routed weight is applied before the intermediate's amax/scale is generated.
amax_unweighted, route_weight = 600., 0.5
assert ue8m0_exp(amax_unweighted) == 128
assert ue8m0_exp(amax_unweighted * route_weight) == 127


def block_config(tokens, ranks, experts, topk):
    expected = tokens * ranks * topk / experts
    covered = expected + expected ** .5
    bm = 16 if expected <= 10 else 32
    if expected > 24:
        blocks = int(np.ceil(covered / 240))
        if blocks == 1 and covered > 192 and experts // ranks < 14:
            blocks = 2
        for bm in [64, 128, 192, 240]:
            if blocks * bm >= covered:
                break
    m1 = 8 if bm <= 16 else 16 if bm <= 64 else 32 if bm <= 192 else 24
    m2 = 8 if bm == 240 else m1
    return bm, m1, m2


def budget(bm, m1, m2, hidden=4608, experts=256):
    bn, bk, epi_warps, dispatch_warps = 128, 128, 8, 4
    pull = hidden  # FP8 activation bytes; FP4 weights still use 1-byte SMEM slots.
    while pull > 8192:
        assert pull % 2 == 0
        pull //= 2
    dispatch = align(experts * 4) + align(pull * dispatch_warps)
    cd1 = (epi_warps // 4) * m1 * (bn // 2) * 2
    cd2 = (epi_warps // 4) * m2 * bn * 2
    cd = align(max(cd1, cd2))  # SharedStorage union: do not add both regions.
    amax = m1 * epi_warps * 4
    fixed_barriers = (dispatch_warps + 2 * 2 + epi_warps * 2 + 2 * 2) * 8
    task_infos = 2 * 32
    fixed = dispatch + cd + amax + fixed_barriers + task_infos + 4
    a = (bm // 2) * bk
    b = bn * bk
    sfa = align(bm, 128) * (bk // 32)
    sfb = bn * (bk // 32)
    per_stage = a + b + sfa + sfb + 16
    capacity = 232448
    stages = (capacity - fixed) // per_stage
    assert stages >= 2
    assert fixed + stages * per_stage <= capacity
    assert fixed + (stages + 1) * per_stage > capacity
    return dict(dispatch=dispatch, cd=cd, amax=amax, fixed=fixed,
                a=a, b=b, sfa=sfa, sfb=sfb, per_stage=per_stage,
                stages=stages, used=fixed + stages * per_stage)


# Independent larger-batch budget example, not A5's model/device configuration.
assert block_config(6400, ranks=4, experts=256, topk=2) == (240, 24, 8)
asymmetric = budget(240, 24, 8)
symmetric = budget(240, 24, 24)  # Counterfactual store tile, not selected config.
assert asymmetric["fixed"] == 26660
assert asymmetric["per_stage"] == 33296
assert asymmetric["stages"] == 6 and symmetric["stages"] == 5
assert symmetric["fixed"] - asymmetric["fixed"] == 6144
old = prior["previous"]
contributions = [old["expert_traces"][e][-1] for e in [1, 3]]
shared = old["expert"](old["x"], old["shared_w1"], old["shared_w2"], 1.)[-1]
np.testing.assert_allclose(prior["out"][1][3], contributions[0] + contributions[1] + shared)
print("shared2 issuance: M4 early; M64 early; M65 tail (BM16/D256/BN128/SM8)")
print("A5 SF source row3 -> shared row12; routed data row17 -> SF row132")
print("packed words:", [hex(int(v)) for v in source_sf[3]])
print("FP8 host budget asymmetric:", asymmetric)
print("counterfactual symmetric:", symmetric)
print("A5 unchanged FP64 result:", np.round(prior["out"][1][3], 6))
print("PASS: issuance/count dependencies, scale coordinates and host resource arithmetic")
