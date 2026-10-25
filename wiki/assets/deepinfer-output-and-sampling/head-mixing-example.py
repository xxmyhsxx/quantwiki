"""CPU teaching reference for nonshifted HCHead; does not import upstream/GPU code.

The prior example's given-coefficient FP64 sampling baseline stays unchanged.
This file takes its post-boundary values, rounds them to BF16 as a chosen input,
and supplies a complete sparse head fn/scale/base. It does not reproduce the
previous post kernel, TF32 MMA, split-K device reduction, or compiled math.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import math
import runpy
import struct

import numpy as np


def f32(value):
    return struct.unpack('<f', struct.pack('<f', float(value)))[0]


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', float(value)))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def serial_mix(residual, mix, cast_each_step=False):
    output = []
    for col in range(len(residual[0])):
        total = 0.0
        for row in range(len(residual)):
            # Explicit separate FP32 multiply/add teaching choice, not a claim
            # about TileLang's contraction into FMA.
            total = f32(total + f32(mix[row] * residual[row][col]))
            if cast_each_step:
                total = bf16(total)
        output.append(bf16(total))
    return output


with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(Path(__file__).with_name('small-tensor-example.py')))
r = [[bf16(v) for v in row] for row in previous['final_residual']]
x = [v for row in r for v in row]
# Four rows, sixteen columns; unspecified weights are zero.
indices, weights = [0,5,10,15],[.5,1,-.5,2]
fn = [[weights[j] if k == indices[j] else 0.0 for k in range(16)] for j in range(4)]
# Nonzero fn coefficients and all inputs are exactly representable in TF32;
# this still does not emulate actual split-K MMA or its reduction ordering.
sq = math.fsum(v*v for v in x)
rho = math.sqrt(sq/len(x)+1e-6)
projection = [math.fsum(a*b for a,b in zip(row,x)) for row in fn]
g = [p/rho for p in projection]
scale, base, pre_eps = .5,[-1,0,.5,-.5],1e-6
logits = [scale*v+b for v,b in zip(g,base)]
mix = [f32(1/(1+math.exp(-v))+pre_eps) for v in logits]
z_before = [math.fsum(mix[j]*r[j][d] for j in range(4)) for d in range(4)]
z = serial_mix(r,mix)
assert sum(mix)>1 and all(0<a<1+pre_eps for a in mix)
assert len(fn)==4 and len(fn[0])==16
assert z == [2.265625,-1.28125,7.21875,1.234375]
# A second D-wide output norm consumes the already BF16 mixed vector.
z_rms = math.sqrt(math.fsum(v*v for v in z)/4+1e-6)
h = [bf16(v/z_rms) for v in z]
# Changing the current state while holding fn/scale/base fixed changes gates.
x_changed=x.copy();x_changed[0]=0.0
rho_changed=math.sqrt(math.fsum(v*v for v in x_changed)/16+1e-6)
g_changed=[math.fsum(a*b for a,b in zip(row,x_changed))/rho_changed for row in fn]
assert not np.allclose(g,g_changed)
# Exact boundary probes: no sigmoid/rsqrt approximation is involved here.
r_probe=[[1.0],[-1.0],[0.0],[0.0]]
a_probe=[.501953125,.5,.5,.5]
assert serial_mix(r_probe,a_probe)==[.001953125]
assert serial_mix(r_probe,[bf16(a) for a in a_probe])==[0.0]
r_sum=[[1.0],[2**-9],[-1.0],[0.0]]
assert serial_mix(r_sum,[.5]*4)==[2**-10]
assert serial_mix(r_sum,[.5]*4,cast_each_step=True)==[0.0]
r_order=[[2**26],[2.0],[-2**26],[0.0]]
assert serial_mix(r_order,[.5]*4)==[0.0]
assert serial_mix([r_order[i] for i in [0,2,1,3]],[.5]*4)==[1.0]
np.set_printoptions(precision=9,suppress=True)
for name,value in [('given_BF16_post_boundary',r),('square_sum_RMS', [sq,rho]),
                   ('sparse_fn_projection',projection),('normalized_projection',g),
                   ('affine_logits',logits),('mix_represented_FP32',mix),('mix_sum',sum(mix)),
                   ('FP64_weighted_reference',z_before),('BF16_mix_output_reference',z),('BF16_output_norm_reference',h)]:
    print(name, np.asarray(value))
print('coefficient prematurely BF16: 2^-9 -> 0')
print('running sum prematurely BF16: 2^-10 -> 0; FP32 order probe: 0 vs 1')
print('PASS: complete parameters, state-dependent independent gates, BF16 output and rounding/order probes')
