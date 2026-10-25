#!/usr/bin/env python3
"""Standard-library arithmetic reference for Strata v0.2.4 Q2_0 experts.

This is NOT device emulation or a model experiment. Synthetic blocks use the
fixture's D=2560, F=640 geometry; only their first 64 weights are nonzero.
Ordinary scaling/accumulation and the CPU scalar correction use explicitly
separate F32 operations; only source-explicit FMAs are fused. Compiler
contraction is not reproduced. Both paths use the SAME math.exp reference with
F32 boundaries, not CUDA __expf or the CPU library's exponential.
"""

import json
import math
import struct
from fractions import Fraction

D, F, K = 2560, 640, 10


def rn32(value):
    """Round a finite rational to IEEE binary32, ties to even (no double round)."""
    x = Fraction(value)
    sign = 0x80000000 if x < 0 else 0
    n, den = abs(x.numerator), x.denominator
    if not n:
        return 0.0
    exp = n.bit_length() - den.bit_length()
    below_power = (n < den << exp) if exp >= 0 else (n << -exp < den)
    if below_power:
        exp -= 1
    unit = max(exp - 23, -149)
    a, b = (n, den << unit) if unit >= 0 else (n << -unit, den)
    mant, rem = divmod(a, b)
    mant += 2 * rem > b or (2 * rem == b and mant % 2 == 1)
    if exp < -126:
        bits = sign | mant
    else:
        if mant == 1 << 24:
            mant >>= 1
            exp += 1
        bits = sign | (0x7F800000 if exp > 127 else ((exp + 127) << 23) | (mant - (1 << 23)))
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def add(a, b):
    return rn32(Fraction(a) + Fraction(b))


def mul(a, b):
    return rn32(Fraction(a) * Fraction(b))


def div(a, b):
    return rn32(Fraction(a) / Fraction(b))


def fma(a, b, c):
    return rn32(Fraction(a) * Fraction(b) + Fraction(c))


def half(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def pack_q2(scale, codes):
    assert len(codes) == 64 and all(0 <= c <= 3 for c in codes)
    return struct.pack('<e', scale) + bytes(sum(codes[i + j] << (2 * j) for j in range(4))
                                           for i in range(0, 64, 4))


def unpack_q2(block):
    assert len(block) == 18
    scale = struct.unpack('<e', block[:2])[0]
    codes = [(block[2 + i // 4] >> (2 * (i % 4))) & 3 for i in range(64)]
    return scale, codes


def decoded(block, artificial=False):
    scale, codes = unpack_q2(block)
    # W* is an ARTIFICIAL comparison, not the original pre-quantization model.
    return [scale * (c - 1) + (((i % 5) - 2) * 0.0003 if artificial else 0)
            for i, c in enumerate(codes)]


def butterfly(values, masks):
    out = list(values)
    for mask in masks:
        before = out
        out = [add(v, before[i ^ mask]) for i, v in enumerate(before)]
    return out


def sub16(parts):
    """iq_kernels.cu row_dot_80_sub16 / row_dot_20_sub16 index trees."""
    assert len(parts) in (20, 80)
    lanes = []
    for t in range(16):
        a = b = 0.0
        for k in range(t, len(parts), 32):
            a = add(a, parts[k])
        for k in range(t + 16, min(64, len(parts)), 32):
            b = add(b, parts[k])
        lanes.append(add(a, b))
    return butterfly(lanes, (8, 4, 2, 1))[0]


def quantize(x, cuda=False):
    """CPU planar ActQ or CUDA Q8_1 fields, separately for each 32 values."""
    assert len(x) % 32 == 0
    chunks = []
    for start in range(0, len(x), 32):
        v = x[start:start + 32]
        amax = max(map(abs, v))
        scale = div(amax, 127)
        if cuda:
            scale = min(scale, 65504.0)  # q8_1_finite; examples remain well below it
        inv = div(1, scale) if scale else 0.0
        q = []
        for xi in v:
            z = div(xi, scale) if cuda and scale else mul(xi, inv)
            # CPU AVX2 adds +/-0.5 in F32 then truncates. CUDA uses roundf.
            qi = math.trunc(add(z, 0.5 if z >= 0 else -0.5)) if not cuda else \
                (math.floor(z + 0.5) if z >= 0 else math.ceil(z - 0.5))
            q.append(max(-127, min(127, qi)))
        raw_sum = butterfly(v, (16, 8, 4, 2, 1))[0]
        chunks.append({'q': q, 'scale': half(scale) if cuda else scale, 'code_scale': scale,
                       'hx': None if cuda else mul(scale, sum(q)),
                       'sum_field': half(max(-65504.0, min(65504.0, raw_sum))) if cuda else sum(q)})
    return chunks


def cpu_row(block, chunks):
    """AVX2 row_multi: 8 FP32 FMA lanes, then scalar correction; bitplane off."""
    # Remaining weight blocks have zero scales; their finite zero updates are omitted.
    dw, codes = unpack_q2(block)
    lanes = [0.0] * 8
    for p in (0, 1):
        a = chunks[p]
        factor = mul(dw, a['scale'])
        for lane in range(8):
            dot = sum(codes[p * 32 + lane * 4 + j] * a['q'][lane * 4 + j] for j in range(4))
            lanes[lane] = fma(factor, dot, lanes[lane])
    corr = mul(dw, add(chunks[0]['hx'], chunks[1]['hx']))
    h = [add(lanes[i], lanes[i + 4]) for i in range(4)]
    return add(add(add(h[0], h[2]), add(h[1], h[3])), -corr)


def cuda_row(block, chunks):
    """Split<42>: exact signed integer dot; explicitly separate F32 scaling."""
    dw, codes = unpack_q2(block)
    parts = [0.0] * len(chunks)
    for p in (0, 1):
        dot = sum((codes[p * 32 + i] - 1) * chunks[p]['q'][i] for i in range(32))
        parts[p] = mul(mul(dw, chunks[p]['scale']), dot)
    return sub16(parts)


def swiglu(g, u, finite32):
    if not finite32:
        return g / (1.0 + math.exp(-g)) * u
    # Common mathematical reference; neither __expf nor the host exp implementation is emulated.
    return mul(div(g, add(1.0, rn32(math.exp(-g)))), u)


def summary(chunks):
    return [{k: c[k] if k != 'q' else c[k][:8] for k in ('scale', 'code_scale', 'q', 'hx', 'sum_field')}
            for c in chunks[:2]]


def expert(x, gate, up, down, mode):
    quantized = mode in ('cpu', 'cuda')
    chunks = quantize(x, mode == 'cuda') if quantized else None
    dot = cpu_row if mode == 'cpu' else cuda_row
    g, u = [], []
    for gb, ub in zip(gate, up):
        if quantized:
            g.append(dot(gb, chunks))
            u.append(dot(ub, chunks))
        else:
            g.append(math.fsum(w * xi for w, xi in zip(decoded(gb, mode == 'W_star'), x)))
            u.append(math.fsum(w * xi for w, xi in zip(decoded(ub, mode == 'W_star'), x)))
    h = [swiglu(g[i % 4], u[i % 4], quantized) for i in range(F)]
    hq = quantize(h, mode == 'cuda') if quantized else None
    y0 = dot(down, hq) if quantized else \
        math.fsum(w * hi for w, hi in zip(decoded(down, mode == 'W_star'), h))
    return {'gate_first4': g, 'up_first4': u, 'h_first4': h[:4], 'down_coordinate0': y0,
            'input_quant_first2': summary(chunks) if quantized else None,
            'hidden_quant_first2': summary(hq) if quantized else None}


WEIGHTS = [rn32(x) for x in (.18, .16, .14, .12, .10, .09, .07, .06, .05, .03)]
SELECTED_RANK, SHARED = 8, rn32(.125)


def combine_reference(part):
    """Common FP64 reference for W* and decoded W; only expert weights change."""
    parts = [rn32((i - 4) * .07) for i in range(K)]
    parts[SELECTED_RANK] = part
    return math.fsum(w * p for w, p in zip(WEIGHTS, parts)) + SHARED


def combine(part, skip=False, renormalize=False):
    # Other expert coordinate values are given F32 inputs, not computed models.
    parts = [rn32((i - 4) * .07) for i in range(K)]
    parts[SELECTED_RANK] = 0.0 if skip else rn32(part)
    weights = list(WEIGHTS)
    if renormalize:  # Deliberately DIFFERENT policy, used only for a negative self-check.
        rest = math.fsum(w for i, w in enumerate(weights) if i != SELECTED_RANK)
        weights = [rn32(w / rest) if i != SELECTED_RANK else 0.0 for i, w in enumerate(weights)]
    value = mul(parts[0], weights[0])
    for i in range(1, K):
        value = fma(parts[i], weights[i], value)
    return add(value, SHARED)


def self_checks():
    b = pack_q2(.25, [0, 1, 2, 3] * 16)
    assert len(b) == 18 and b[2] == 0xE4 and decoded(b)[:4] == [-.25, 0, .25, .5]
    assert pack_q2(*unpack_q2(b)) == b
    assert rn32(Fraction(1) + Fraction(1, 1 << 24)) == 1.0
    assert rn32(Fraction(1, 1 << 150)) == 0.0
    a, b = 1 + 2 ** -23, 1 - 2 ** -23
    assert add(mul(a, b), -1) == 0 and fma(a, b, -1) == -(2 ** -46)
    boundary = [rn32(x) for x in [127, .5, -.5] + [0] * 29]
    assert quantize(boundary)[0]['q'][:3] == [127, 1, -1]
    assert quantize(boundary, True)[0]['q'][:3] == [127, 1, -1]
    assert quantize([0.0] * 32, True)[0]['q'] == [0] * 32
    unit = [1.0] + [0.0] * 31
    assert quantize(unit)[0]['scale'] != quantize(unit, True)[0]['scale']
    token1 = [rn32((((17 * i + 11) % 97) - 48) / 44) for i in range(64)]
    cpu_q, cuda_q = quantize(token1), quantize(token1, True)
    assert (cpu_q[0]['q'][15], cuda_q[0]['q'][15]) == (63, 64)
    assert (cpu_q[1]['q'][3], cuda_q[1]['q'][3]) == (-63, -64)
    # Code 1 is zero; this chosen integer input makes both offset paths exact.
    zero_weights = pack_q2(.25, [1] * 64)
    assert cpu_row(zero_weights, quantize([127.0] * 32 + [254.0] * 32)) == 0.0
    # Ordinary inputs can leave a residual because the two paths round separately.
    assert cpu_row(zero_weights, cpu_q) == -4.470348358154297e-08
    # Real row inputs yield lanes [2**60, 1, -2**60, 0, ...] with zero correction.
    x, codes = [0.0] * 64, [0] * 64
    x[0], x[8], x[36], x[40] = 2.0 ** 60, -(2.0 ** 60), 1.0, -1.0
    codes[0] = codes[8] = codes[36] = 1
    assert cpu_row(pack_q2(1.0, codes), quantize(x)) == 1.0
    assert sub16(list(range(1, 81))) == 3240 and sub16(list(range(1, 21))) == 210
    # Unlike exact small integer sums, cancellation makes the lane tree observable.
    cancellation = [float(2 ** 60), -float(2 ** 60), 1.0] + [0.0] * 77
    assert sub16(cancellation) == 0.0
    # A lane visits t, t+32, t+64 before the butterfly; reversing that order loses 1.
    lane_cancellation = [0.0] * 80
    lane_cancellation[0], lane_cancellation[32], lane_cancellation[64] = 2.0 ** 60, -(2.0 ** 60), 1.0
    assert sub16(lane_cancellation) == 1.0
    assert combine(1.0, True) == combine(0.0) != combine(1.0, True, True)


def main():
    self_checks()
    gate = [pack_q2(.013 + .003 * j, [(i * (2 * j + 3) + i // 7 + j) % 4 for i in range(64)]) for j in range(4)]
    up = [pack_q2(.020 - .002 * j, [(i * (2 * j + 5) + i // 5 + j + 1) % 4 for i in range(64)]) for j in range(4)]
    down = pack_q2(.021, [(3 * i + i // 5 + 1) % 4 for i in range(64)])
    tokens = []
    for t in range(2):
        x = [rn32((((17 * i + 11 * t) % 97) - 48) / (37 + 7 * t)) for i in range(64)] + [0.0] * (D - 64)
        paths = {mode: expert(x, gate, up, down, mode) for mode in ('W_star', 'format', 'cpu', 'cuda')}
        output = {mode: (combine if mode in ('cpu', 'cuda') else combine_reference)(result['down_coordinate0'])
                  for mode, result in paths.items()}
        fmt_error = Fraction(output['format']) - Fraction(output['W_star'])
        errors = {'artificial_format_difference': float(fmt_error)}
        for mode in ('cpu', 'cuda'):
            arithmetic = Fraction(output[mode]) - Fraction(output['format'])
            total = Fraction(output[mode]) - Fraction(output['W_star'])
            assert fmt_error + arithmetic == total
            skipped = combine(paths[mode]['down_coordinate0'], True)
            skip_difference = Fraction(skipped) - Fraction(output[mode])
            assert fmt_error + arithmetic + skip_difference == Fraction(skipped) - Fraction(output['W_star'])
            errors[mode] = {'arithmetic_difference': float(arithmetic), 'total_difference': float(total),
                            'skip_result': skipped, 'skip_difference': float(skip_difference)}
        ey = {mode: result['down_coordinate0'] for mode, result in paths.items()}
        expert_errors = {'artificial_format_difference': ey['format'] - ey['W_star'],
                         'cpu_arithmetic_difference': ey['cpu'] - ey['format'],
                         'cuda_arithmetic_difference': ey['cuda'] - ey['format']}
        tokens.append({'token': t, 'paths': paths, 'expert_coordinate0_differences': expert_errors,
                       'combined_coordinate0': output, 'differences': errors})
    print(json.dumps({'kind': 'synthetic arithmetic reference, not device emulation',
                      'geometry': {'D': D, 'F': F, 'tokens': 2, 'router_K': K, 'selected_rank_zero_based': SELECTED_RANK},
                      'weight_block_example_hex': gate[0].hex(), 'router_weights_unchanged_on_skip': WEIGHTS,
                      'shared_coordinate0_given': SHARED,
                      'limits': ['Only first 64 weights per row are nonzero; 4 GU row kinds repeat through F=640.',
                                 'Only down output coordinate 0 is computed; other down rows can have zero scales.',
                                 'W_star adds an artificial perturbation; no original full-precision model is available.',
                                 'Skip assumes this expert is nonresident at rank 8 for both tokens; VRAM hits are not skipped.',
                                 'W_star and format use the same FP64 expert and combine reference; only weights change.',
                                 'CPU/CUDA paths share a chosen F32 exp reference; real host/device exp differences are excluded.',
                                 'Ordinary scalar operations use separate RN F32 arithmetic; compiler contraction is not reproduced.',
                                 'No upstream import, native kernel execution, device accuracy or performance measurement.'],
                      'self_checks': 'passed: bytes, ties, exact FMA, quantization, trees, decomposition, skip',
                      'tokens': tokens}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
