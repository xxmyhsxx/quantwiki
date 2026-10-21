"""CPU numerical teaching for the pinned Mega MoE L1 epilogue, continuing A5.

Given FP32 accumulator values reuse the preceding A5 projections; they are NOT
real FP8xFP4 MMA results. BF16 and finite E4M3 RNE are explicitly modeled.
exp is a host high-precision reference rounded to FP32, not CUDA expf/__expf.
Artificial one-ULP exp/reciprocal perturbations show sensitivity, not GPU error.
No upstream/PyTorch/GPU, TMEM ordering, CUDA FTZ, native reduction or timing.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               'deepinfer-parallel-group-handoff' / 'small-request-example.py'))
old = prior['previous']


def bf16_rne(x):
    a = np.asarray(x, dtype=np.float32)
    assert np.isfinite(a).all()  # This teaching codec only promises finite input.
    bits = a.view(np.uint32)
    rounded = bits + np.uint32(0x7fff) + ((bits >> 16) & np.uint32(1))
    return (rounded & np.uint32(0xffff0000)).view(np.float32)


np.testing.assert_array_equal(bf16_rne([1.00390625, 1.01171875]), [1., 1.015625])
np.testing.assert_array_equal(bf16_rne([1.0039, -1.0039, 2.006]), [1., -1., 2.])


def weighted_swiglu64(g, u, weight, clamp=2.):
    g = np.minimum(np.asarray(g, dtype=float), clamp)
    u = np.clip(np.asarray(u, dtype=float), -clamp, clamp)
    return g / (1. + np.exp(-g)) * u * weight


def epilogue_cpu(g, u, weight, clamp=2., perturb=False):
    # Round first, BF16 clamp (C2 exactly representable), widen exactly to FP32.
    bg, bu = bf16_rne(g), bf16_rne(u)
    c = bf16_rne(clamp)
    cg, cu = np.minimum(bg, c), np.clip(bu, -c, c)
    e = np.exp(-cg.astype(float)).astype(np.float32)
    if perturb:
        e = np.nextafter(e, np.float32(np.inf))
    d = (np.float32(1.) + e).astype(np.float32)
    if perturb:
        reciprocal = np.nextafter((np.float32(1.) / d).astype(np.float32), np.float32(np.inf))
        silu = (cg * reciprocal).astype(np.float32)
    else:
        silu = (cg / d).astype(np.float32)
    activation = (silu * cu).astype(np.float32)
    weighted = (activation * np.float32(weight)).astype(np.float32)
    return dict(bg=bg, bu=bu, gate=cg, up=cu, silu=silu, h=weighted)


def ue8m0_exp(amax):
    bits = int(np.asarray(amax, dtype=np.float32).view(np.uint32))
    return max((bits + ((1 << 23) - 1) - (0x60 << 16)) >> 23, 113) - 8


# Finite positive E4M3 codebook, including subnormals and the exponent15 finite
# values through code0x7e=448. Code0x7f is NaN, not Infinity or a finite value.
codes_positive = np.arange(127, dtype=np.uint8)
exp_field, mantissa = codes_positive >> 3, codes_positive & 7
fp8_grid = np.where(exp_field == 0, mantissa.astype(float) * 2. ** -9,
                    (1. + mantissa / 8.) * 2. ** (exp_field.astype(int) - 7))
assert fp8_grid[-1] == 448. and fp8_grid[1] == 2. ** -9


def e4m3_rne_satfinite(x):
    a = np.asarray(x, dtype=np.float32)
    assert np.isfinite(a).all()
    magnitude = np.minimum(abs(a.astype(float)), 448.)
    distance = abs(magnitude[..., None] - fp8_grid)
    minimum = distance.min(axis=-1, keepdims=True)
    tie = distance == minimum
    # Prefer the even low bit on ties; finite overflow saturates to max grid.
    rank = np.where(tie, (codes_positive & 1).astype(int), 2)
    code = rank.argmin(axis=-1).astype(np.uint8)
    code = code | (np.signbit(a).astype(np.uint8) << 7)
    q = np.copysign(fp8_grid[code & 127], a).astype(np.float32)
    return code, q


def requantize(h):
    # Put the two toy channels in one real 32-channel scale group; zero-pad rest.
    padded = np.zeros(32, dtype=np.float32)
    padded[:len(h)] = h
    exponent = ue8m0_exp(np.max(abs(padded)))
    sf = np.float32(2. ** (exponent - 127))
    normalized = (padded * np.float32(1. / sf)).astype(np.float32)
    code, q = e4m3_rne_satfinite(normalized)
    restored = (q * sf).astype(np.float32)
    return dict(exponent=exponent, sf=sf, code=code, q=q, restored=restored[:len(h)])


assert e4m3_rne_satfinite([1.0625, 1.1875, 1000.])[1].tolist() == [1., 1.25, 448.]
assert e4m3_rne_satfinite([np.finfo(np.float32).max])[1][0] == 448.
assert np.signbit(e4m3_rne_satfinite([-0.])[1][0])
assert ue8m0_exp(0.) == 105

traces, slots = {}, {}
for label, g, u, weight, w2, exact_trace in [
    ('expert1', [1., -1.], [2., 1.], .5, old['w2'][1], old['expert_traces'][1]),
    ('expert3', [3., -3.], [-1., 4.], 1., old['w2'][3], old['expert_traces'][3]),
    ('shared', [.5, -.5], [1., 2.], 1., old['shared_w2'], None),
]:
    state = epilogue_cpu(g, u, weight)
    reference = weighted_swiglu64(g, u, weight)
    quant = requantize(state['h'])
    perturbed = epilogue_cpu(g, u, weight, perturb=True)
    # No midpoint is crossed by this artificial perturbation in the main A5 case.
    np.testing.assert_array_equal(requantize(perturbed['h'])['code'], quant['code'])
    down32 = (quant['restored'] @ np.asarray(w2, dtype=np.float32).T).astype(np.float32)
    slot = bf16_rne(down32)
    np.testing.assert_array_equal(down32.astype(float), quant['restored'].astype(float) @ np.asarray(w2, dtype=float).T)
    np.testing.assert_array_equal(slot, down32)  # This toy down adds no BF16 loss.
    traces[label] = dict(state=state, reference=reference, quant=quant,
                         down32=down32, slot=slot, perturbed=perturbed['h'])
    slots[label] = slot
    if exact_trace is not None:
        np.testing.assert_allclose(reference, exact_trace[-2], atol=1e-14)

np.testing.assert_array_equal(traces['expert1']['quant']['restored'], [.75, -.140625])
np.testing.assert_array_equal(traces['expert3']['quant']['restored'], [-1.75, -.28125])
np.testing.assert_array_equal(traces['shared']['quant']['restored'], [.3125, -.375])
# Real Mega combine order: shared slot first, then routed top-k slots0 and1.
combined32 = np.zeros(4, dtype=np.float32)
for label in ['shared', 'expert1', 'expert3']:
    combined32 = (combined32 + slots[label]).astype(np.float32)
output_bf16 = bf16_rne(combined32)
np.testing.assert_array_equal(output_bf16, combined32)  # Also exact for this toy sum.
np.testing.assert_array_equal(output_bf16, [-.96875, -1.984375, 2.359375, .546875])
assert not np.allclose(output_bf16, old['output'][0])

# Nearby, prescribed FP32 accumulators reveal a BF16 effect hidden by exact
# integers in the original A5 example. They do not estimate true GEMM1 error.
probe_g = np.array([1.0039, -1.0039], dtype=np.float32)
probe_u = np.array([2.006, 1.0039], dtype=np.float32)
probe64 = weighted_swiglu64(probe_g, probe_u, .5)
probe_bf16_inputs64 = weighted_swiglu64(bf16_rne(probe_g), bf16_rne(probe_u), .5)
assert np.max(abs(probe_bf16_inputs64 - probe64)) > 1e-3
probe32 = epilogue_cpu(probe_g, probe_u, .5)['h']
assert np.max(abs(probe32 - probe_bf16_inputs64)) < 1e-6
# Clamp is the specified function, not a numerical implementation error.
assert traces['expert3']['state']['gate'].tolist() == [2., -3.]
assert traces['expert3']['state']['up'].tolist() == [-1., 2.]
symmetric_wrong = weighted_swiglu64([2., -2.], [-1., 2.], 1.)
assert abs(symmetric_wrong[1] - traces['expert3']['reference'][1]) > .1

# Independent FP8 midpoint probe, not a measured fast_math discrepancy.
mid = np.float32(1.0625)
neighbors = np.array([np.nextafter(mid, np.float32(-np.inf)), mid,
                      np.nextafter(mid, np.float32(np.inf))], dtype=np.float32)
np.testing.assert_array_equal(e4m3_rne_satfinite(neighbors)[1], [1., 1., 1.125])
assert e4m3_rne_satfinite([1.0626])[1][0] == 1.125
assert e4m3_rne_satfinite(bf16_rne([1.0626]))[1][0] == 1.
# Amax crosses 448*2^-9: the scale doubles; a tiny companion goes to zero.
amax = np.float32(.875)
tiny = np.float32(2. ** -18)
before = requantize([amax, tiny])
after = requantize([np.nextafter(amax, np.float32(np.inf)), tiny])
assert (before['sf'], after['sf']) == (2. ** -9, 2. ** -8)
assert before['restored'][1] == tiny and after['restored'][1] == 0
# At the same transition, the large restored value remains .875 in both cases.
assert before['restored'][0] == after['restored'][0] == amax

# Mathematically moving route_weight across a linear down is valid, but moving
# it across requantization is not a universal bitwise identity (non-power-of-two).
unweighted = epilogue_cpu([1., -1.], [2., 1.], 1.)['h']
inside = requantize((unweighted * np.float32(.3)).astype(np.float32))['restored']
outside = (requantize(unweighted)['restored'] * np.float32(.3)).astype(np.float32)
assert not np.array_equal(inside, outside)

np.set_printoptions(precision=9, suppress=True)
for label, t in traces.items():
    print(label, 'h32=', t['state']['h'], 'SF=', t['quant']['sf'],
          'q=', t['quant']['q'][:2], 'h_restored=', t['quant']['restored'])
    print('  activation FP32-reference delta=', t['state']['h'].astype(float) - t['reference'],
          '; requant delta=', t['quant']['restored'] - t['state']['h'])
print('nearby probe exact=', probe64, '; BF16-input reference=', probe_bf16_inputs64, '; CPU FP32=', probe32)
print('teaching output BF16=', output_bf16, '; original FP64=', old['output'][0])
print('midpoint=', neighbors, '->', e4m3_rne_satfinite(neighbors)[1])
print('amax scale transition=', before['sf'], '->', after['sf'], '; tiny=', tiny, '->0')
print('PASS: order, finite codecs, asymmetric clamp, independent rounding/threshold probes and A5 continuation')
