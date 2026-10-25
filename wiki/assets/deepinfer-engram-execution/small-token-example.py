"""CPU teaching arithmetic for the fixed Engram path; no upstream/GPU imports.

Small m=2,D=2 values illustrate equations, not supported CUDA launch shapes.
Python float models real-valued equations, not TileLang reductions/instructions.
"""
import math
import struct


def bf16(x):
    bits = struct.unpack('<I', struct.pack('<f', x))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def history_row(tokens, pos, size, pad=0, sentinel=-1):
    row, hit_image = [], False
    for r in range(size):
        v = tokens[pos-r] if pos-r >= 0 else pad
        hit_image = hit_image or v == sentinel
        row.append(pad if hit_image else v)
    return row


def hash_entries(row, multipliers, sizes):
    assert len(row) == len(multipliers) == len(sizes) + 1
    hashed, offset, result = 0, 0, []
    for i, (token, multiplier) in enumerate(zip(row, multipliers)):
        hashed ^= token * multiplier
        if i:
            # One head per n-gram in this example; all products fit signed int64.
            result.append(hashed % sizes[i-1] + offset)
            offset += sizes[i-1]
    return result


def gate(x, k, v, eps=1e-6, clamp=1e-6):
    # Unit RMS weights; CUDA formula uses copysign even at zero.
    d = len(x)
    s = sum(a*b for a,b in zip(x,k)) / math.sqrt(
        (sum(a*a for a in x)/d + eps) * (sum(b*b for b in k)/d + eps)) / math.sqrt(d)
    t = math.copysign(math.sqrt(max(abs(s), clamp)), s)
    g = 1/(1+math.exp(-t))
    z = [a+g*b for a,b in zip(x,v)]
    return s,g,z,[bf16(a) for a in z]


tokens = [4,1,0,3,1,4,2]
row = history_row(tokens,6,3)
assert row == [2,4,1]
assert history_row(tokens,0,3) == [4,0,0]
assert history_row([4,-1,2],2,3) == [2,0,0]
indices = hash_entries(row,[3,5,129],[257,263])
assert indices == [18,404]
shard_rows = 384  # ceil((257+263)/lcm(256,2))*lcm(256,2)/2
assert [(g//shard_rows,g%shard_rows) for g in indices] == [(0,18),(1,20)]
# Only these two table rows are needed; concatenate in query entry order.
table = {18:[1,0],404:[0,1]}
e = sum((table[g] for g in indices),[])
assert e == [1,0,0,1]
w = [[1,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,-1],[2,0,0,0],[0,0,0,-2]]
kv = [sum(a*b for a,b in zip(r,e)) for r in w]
assert kv == [1,0,0,-1,2,-2]
print('history',row,'hash IDs',indices,'owner/local',[(g//384,g%384) for g in indices])
print('retrieved',e,'projection k0/k1/v',kv)
for x,k in [([1,0],kv[:2]),([0,1],kv[2:4])]:
    s,g,z,y = gate(x,k,kv[4:])
    print('lane',x,'normalized dot',s,'gate',g,'before BF16',z,'BF16 reference',y)
# CUDA copysign versus PyTorch reference sign at exactly zero.
s,g,z,y = gate([1,0],[0,1],[2,-2])
assert s == 0 and g > .5
print('zero dot: CUDA-equation gate',g,'PyTorch sign-equation gate',.5)
# Previous q=3: old drafts [4,9], accepted only 4; new anchor2/draft0.
win, curr, nextn, accepted = [3,1,4,9],[2,0],2,1
base = len(win)-(nextn-accepted)
rows = [[curr[j-r] if j>=r else win[base+j-r] for r in range(3)] for j in range(2)]
assert rows == [[2,4,1],[0,2,4]] and all(9 not in r for r in rows)
print('ZOS corrected history',rows,'rejected old draft9 excluded')
print('PASS: history order/pad/image barrier, table addresses, concat/projection, gate and rejected-tail exclusion')
