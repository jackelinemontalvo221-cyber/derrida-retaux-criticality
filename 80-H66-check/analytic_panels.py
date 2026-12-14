"""Run exact endpoint trajectories and verify analytic disks on each subinterval."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path
from argparse import ArgumentParser
import json, runpy

HERE=Path(__file__).resolve().parent


def panel(args):
    j,count,late,base=args
    start=F(8123,8)+F(j,count)
    end=start+F(1,count)
    api=runpy.run_path(str(HERE/'analytic.py'))
    m,k=1024,160
    rows,tail=api['prepare'](m,k,late,start,end)
    assert 0<=tail['two_negative_moment']<1
    radii=[1/8,5/32,3/16,7/32,1/4,9/32,5/16]
    disks=[api['bound'](rows,tail,m,k,late,float(start),r) for r in radii]
    out=dict(j=j,left=str(start),right=str(end),stopping=tail,disks=disks)
    name=HERE/f'{base}-{j:02}.json'
    name.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(j, 'bound at 3/16',disks[2].get('norm'), 'real error',disks[2].get('uniform_error'),flush=True)
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--late',type=int,default=8)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--base',default='analytic-panel')
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        result=list(pool.map(panel,[(j,args.count,args.late,args.base) for j in range(args.count)]))
    (HERE/(args.base+'s.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
