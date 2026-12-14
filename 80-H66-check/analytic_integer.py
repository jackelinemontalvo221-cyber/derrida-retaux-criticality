"""Independent all-integer majorant for the disk of radius 7/32.

The real-parameter endpoint trajectory is the dyadic calculation in analytic.py.
Binary floats only store directed upper endpoints for that kernel; converting
each endpoint back to its exact fraction introduces no further ambiguity.
"""
from fractions import Fraction as F
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
import ctypes, json, runpy


HERE=Path(__file__).resolve().parent
api=runpy.run_path(str(HERE/'analytic.py'))
up=api['up']
M,K,J=1024,160,8
BITS=144
S=1<<BITS


def ceilq(x):
    return -(-x.numerator//x.denominator)


class Product:
    def __init__(self):
        self.e=runpy.run_path(str(HERE.parent/'17-H6-check'/'certificate_binary.py'))['PackedSquare'](1,None)
        assert self.e.gmp
        self.other=ctypes.create_string_buffer(ctypes.sizeof(self.e.z))
        self.e.init(self.other)

    def low(self,a,b):
        e=self.e
        n=len(a)
        assert len(b)==n
        slot=up(max(a).bit_length()+max(b).bit_length()+n.bit_length()+1,8)
        raw=b''.join(t.to_bytes(slot,'little') for t in a)
        e.load(e.z,len(raw),-1,1,0,0,raw)
        if a is b: operand=e.z
        else:
            rawb=b''.join(t.to_bytes(slot,'little') for t in b)
            e.load(self.other,len(rawb),-1,1,0,0,rawb)
            operand=self.other
        e.sqr(e.z,e.z,operand)
        buf=ctypes.create_string_buffer(2*len(raw))
        count=ctypes.c_size_t()
        e.dump(buf,ctypes.byref(count),-1,1,0,0,e.z)
        assert count.value<=len(buf)
        data=buf.raw
        return [int.from_bytes(data[j:j+slot],'little') for j in range(0,n*slot,slot)]

    def close(self):
        self.e.clear(self.other)
        self.e.close()


def panel(config):
    j,m,start,end,radius=config
    api['seed_check']()
    rows,stopping=api['prepare'](m,K,J,start,end)
    t=start-radius
    ncoeff=rows.shape[1]
    assert 11*m//10/t<F(9,8) and t>1000
    prod=Product()
    g=1/(1-2/t)
    coeff=F(83,10)*radius/t**3
    powceil=S
    v=[]
    for k in range(ncoeff):
        v.append(ceilq(coeff*(1+k/t)*powceil) if k<11*m//10 else 0)
        powceil=ceilq(powceil*g)
    corrections=F(0)
    atoms=None
    for n in range(m+J):
        if n==m:
            mean_perturb=sum(F(a,S<<i) for i,a in enumerate(v[:K]))
            v=v[:J+1]
        row=[ceilq(F(float(x))*S) for x in rows[n,:len(v)]]
        if n>=m-22:
            env=[]
            for i in range(m+J-n+1):
                upper=row[i]+v[i]+(2*v[i-1] if i else 0)
                env.append(up(upper,1<<i))
            atoms=env if atoms is None else [min(a,b) for a,b in zip(atoms,env)]
            if n>=m:corrections+=F(atoms[0]**2,(S*S)<<(n-m+1))
            raw=prod.low(atoms,atoms)
            raw[1]+=raw[0]
            atoms=[up(x,S) for x in raw[1:]]
        pv=prod.low(row,v)
        vv=prod.low(v,v)
        v=[up(2*p+2*x+y,2*S) for p,x,y in zip(pv[1:],vv,vv[1:])]
    prod.close()
    norm=K+1+mean_perturb+corrections
    loss=F(stopping['excess_at_M'])+F(stopping['two_negative_moment'])**2/(4<<J)
    assert F(stopping['two_negative_moment'])<1
    assert norm<163 and loss<F(66,10**25)
    return dict(j=j,M=m,radius=str(radius),start=str(start),end=str(end),norm_millionths_upper=ceilq(norm*10**6),
                error_times_1e28_upper=ceilq(loss*10**28))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--local',action='store_true')
    args=p.parse_args()
    if args.local:
        old=json.loads((HERE.parent/'79-H65-check'/'q2048-tight.json').read_text())['rows']
        configs=[]
        for row in old:
            c=F(round(1024*sum(map(F,row['s_lo_hi']))/2),1024)
            configs.append((row['phase'],2048,c-F(1,64),c+F(1,64),F(1,8)))
        name='analytic-local-certificate.json'
    else:
        configs=[(j,1024,F(8123,8)+F(j,16),F(8123,8)+F(j+1,16),F(7,32)) for j in range(16)]
        name='analytic-disk-certificate.json'
    with ProcessPoolExecutor(max_workers=4) as pool:
        out=[]
        for row in pool.map(panel,configs):
            out.append(row);print(row,flush=True)
    (HERE/name).write_text(json.dumps(out,indent=2),encoding='utf-8')
