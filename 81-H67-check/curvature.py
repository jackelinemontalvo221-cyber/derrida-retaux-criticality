"""Certified curvature of the H66 finite proxy and a transfer test for the true clock."""
from fractions import Fraction as Q
from math import comb, prod
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
h66 = runpy.run_path(str(HERE.parent / '80-H66-check' / 'extrema.py'))
outward = h66['outward']


def derivative_error(eps, B, R, n, step):
    # Derivatives of the interpolant on 0, ±step, ..., ±n*step.
    weights = [Q((-1)**(j+1)*comb(2*n, n-j), comb(2*n, n))
               for j in range(1, n+1)]
    w1 = [w/j for j, w in enumerate(weights, 1)]
    w2 = [2*w/j**2 for j, w in enumerate(weights, 1)]
    l1 = 2*sum(map(abs, w1))/step
    l2 = 2*(abs(sum(w2))+sum(map(abs, w2)))/step**2
    assert n*step < R
    q = prod((j*step)**2 / (R**2-(j*step)**2) for j in range(1,n+1))
    return l1*eps+B*q/R, l2*eps+2*B*q/R**2


def lobatto_error(eps, B, R, degree, a):
    """Odd degree gives the first derivative; even gives the second."""
    r=R/a
    assert r>1
    # U_(degree-1)(r), the Chebyshev polynomial of the second kind.
    prev,cur=Q(0),Q(1)
    for _ in range(1,degree):
        prev,cur=cur,2*r*cur-prev
    denominator=(r*r-1)*cur
    if degree%2:
        return eps*degree/a+B/(R*denominator)
    return eps*(degree/a)**2+2*B*degree/(a*R*denominator)


def curvature_from_errors(eps, d1, d2):
    # J(u) is compared to H(u)=exp(-log(2) h(u)).
    ln_lo,ln_hi = Q('.69314'),Q('.69315')
    pi_lo,pi_hi=Q('3.14159'),Q('3.14160')
    Hlow,Hhigh=Q(99999999,10**8),Q(100000001,10**8)
    A,B1,D,J=(h66[k] for k in ('A','B','D','F'))
    amp_l,amp_h=h66['sqrt_bounds'](A*A+B1*B1)
    harm=h66['sqrt_bounds'](D*D+J*J)[1]
    slope=2*pi_hi*(amp_h+2*harm)
    hmax=(2*pi_hi)**2*(amp_h+4*harm)
    # Both closed u intervals are within 1/1000 of the respective stationary
    # point of the first harmonic. This includes every H66 candidate.
    hmin=(2*pi_lo)**2*amp_l*(1-(2*pi_hi/1000)**2/2)-(4*pi_hi)**2*harm
    assert hmin>Q('1.87e-7') and hmax<Q('1.875e-7')
    Hcurv_low=Hlow*(ln_lo*hmin-ln_hi**2*slope**2)
    Hcurv_high=Hhigh*(ln_hi*hmax+ln_hi**2*slope**2)
    Wlo,Whi=Hlow-eps,Hhigh+eps
    Wprime=Hhigh*ln_hi*slope+d1
    # Positive lower and upper for |(-log_2 W)''| for either sign.
    lower=((Hcurv_low-d2)/Whi-Wprime**2/Wlo**2)/ln_hi
    upper=((Hcurv_high+d2)/Wlo+Wprime**2/Wlo**2)/ln_lo
    assert lower>0
    slope_bound=Wprime/(ln_lo*Wlo)
    assert slope_bound<Q('5e-8')
    # At an extremum J'=0, and the H66 first harmonic has a unique root
    # of its slope at a point p of this window. Bound |u-p| by the slope.
    first_harmonic_curv=hmin+(4*pi_hi)**2*harm
    loc=(d1/(ln_lo*Hlow)+4*pi_hi*harm)/first_harmonic_curv
    phases={}
    for label,shift in [('min',Q(1,2)),('max',Q(0))]:
        a,b=Q('.64047374')-shift,Q('.64047378')-shift
        phases[label]=outward([a-loc-Q('1e-8'),b+loc+Q('1e-8')],9)
    return {"second_derivative_error_upper":outward([0,d2],22)[1],
            "first_derivative_error_upper":outward([0,d1],22)[1],
            "curvature_magnitude":outward([lower,upper],20),
            "extremal_phases_if_true_clock":phases,
            "phase_curvature_magnitude_if_true_clock":outward(
                [lower/(1+slope_bound)**3,upper/(1-slope_bound)**3],20)}


def curvature(eps, B, R, n, step, omitted_derivative=Q(0)):
    d1,d2 = derivative_error(eps, B, R, n, step)
    return curvature_from_errors(eps,d1+omitted_derivative,d2+omitted_derivative)


def lobatto_case(R, B, first_tail=Q(0), second_tail=Q(0)):
    eps=Q('6.7e-16')
    a1,a2=Q(53,100)*R,Q(55,100)*R
    assert max(a1,a2)<Q('.014')
    return curvature_from_errors(eps,lobatto_error(eps,B,R,33,a1)+first_tail,
                                  lobatto_error(eps,B,R,34,a2)+second_tail)


def wide_case():
    eps=Q('6.59e-16')
    R,B=Q(1,16),366
    a1,a2=Q('.015'),Q('.0144')
    first=lobatto_error(eps,B,R,19,a1)
    second=lobatto_error(eps,B,R,18,a2)
    result=curvature_from_errors(eps,first,second)
    C,A,B1,D,F=(h66[k] for k in ('C','A','B','D','F'))
    amp_l,amp_h=h66['sqrt_bounds'](A*A+B1*B1)
    harm=h66['sqrt_bounds'](D*D+F*F)[1]
    tau_l,tau_h=2*Q('3.14159'),2*Q('3.14160')
    cos_lower=1-(tau_h/1000)**2/2
    hmin=tau_l**2*amp_l*cos_lower-(2*tau_h)**2*harm
    loc=first/(Q('.69314')*Q('.99999999')*hmin)
    def hprime_over_tau(x):
        c,s=h66['trig'](x)
        return -A*s+B1*c-4*D*s*c+2*F*(c*c-s*s)
    for label,p,sign in [('min',Q('.140473774745'),1),('max',Q('.640473729877'),-1)]:
        low,high=p-Q('1e-12'),p+Q('1e-12')
        assert sign*hprime_over_tau(low)<-Q('1e-30')
        assert sign*hprime_over_tau(high)>Q('1e-30')
        # The certified harmonic root is unique because |h''| >= hmin.
        # Throughout each real candidate window f lies between h +/- 9.50e-16.
        if label=='min':
            flo,fhi=C-amp_h,C-amp_l*cos_lower
        else:
            flo,fhi=C+amp_l*cos_lower,C+amp_h
        error=harm+Q('9.50e-16')
        result['extremal_phases_if_true_clock'][label]=outward(
            [low-loc+flo-error,high+loc+fhi+error],10)
    return result


def certify():
    # Q below denotes the normalized finite proxy W, on |u-u_*| <= 1/20.
    assert Q(1,20)+Q(9,4)*Q(51,1000)/(2000-Q(51,1000)) < Q(51,1000)
    assert Q(51,1000)<Q(1,8)
    panels=h66['local_bounds']()
    intervals={'9/64':[Q('.14030'),Q('.14065')], '41/64':[Q('.64030'),Q('.64065')]}
    proof_panels={p['j']:p for p in h66['read']('analytic-local-certificate.json')}
    for name in ['energy-valley-wide.json','energy-peak-wide.json']:
        energy=json.loads((HERE/name).read_bytes())
        panel=proof_panels[energy['phase']]
        assert list(map(Q,energy['s_interval']))==[Q(panel['start']),Q(panel['end'])]
        assert Q(energy['radius'])>=Q(1,16) and Q(energy['energy_upper'])<182
        assert Q(energy['terminal_negative_norm_upper'])<Q(1,2)
    for key,(left,right,err) in panels.items():
        a,b=intervals[key]
        assert left<a-Q('.015')<b+Q('.015')<right
        assert 2*(err-h66['clock_error'](2048))*Q(49,150) < Q('4.2e-20')
        assert err<Q('9.50e-16')
    # The H66 real f-h bound implies |2^-f-2^-h|<6.7e-16.
    assert Q('.69315')*Q('1.00000002')*Q('9.50e-16')<Q('6.59e-16')
    amplitude=h66['sqrt_bounds'](h66['A']**2+h66['B']**2)[1]
    harmonic=h66['sqrt_bounds'](h66['D']**2+h66['F']**2)[1]
    tau=2*Q('3.14160')
    assert tau**2*amplitude/1000+2*tau*harmonic<Q('1.89e-10')
    assert Q('9.50e-16')+Q('1.89e-10')*Q('1e-8')<Q('9.52e-16')
    assert Q('1.87e-7')-4*Q('9.52e-16')/Q('.00015')**2>Q('1.7e-8')
    return {
        "u_intervals":{k:outward(v,6) for k,v in intervals.items()},
        "finite_proxy":curvature(Q('4.2e-20'),326,Q(1,20),15,Q(1,2000)),
        "conditional_true_normalized_energy": {
            "disk_radius_1_over_200_norm_200":curvature(Q('6.7e-16'),200,Q(1,200),15,Q(13,60000)),
            "disk_radius_1_over_100_norm_1e9":curvature(Q('6.7e-16'),10**9,Q(1,100),21,Q(1,3200)),
            "core_disk_radius_1_over_100_norm_500_tail_derivatives_1e-9":
                curvature(Q('6.7e-16'),500,Q(1,100),21,Q(1,3200),Q('1e-9')),
            "core_disk_radius_1_over_100_norm_1e9_tail_derivatives_1e-9":
                curvature(Q('6.7e-16'),10**9,Q(1,100),21,Q(1,3200),Q('1e-9')),
        },
        "lobatto":{
            "true_energy_disk_1_over_16_norm_366":wide_case(),
            "true_energy_disk_1_over_64_norm_334":lobatto_case(Q(1,64),334),
            "full_disk_1_over_100_norm_500":lobatto_case(Q(1,100),500),
            "full_disk_1_over_64_norm_500":lobatto_case(Q(1,64),500),
            "split_disk_1_over_100_norm_500":lobatto_case(Q(1,100),500,Q('1e-14'),Q('1e-9')),
        },
        "true_symmetric_difference_step_floor":'0.00015',
    }

if __name__=='__main__':
    result=certify()
    print(json.dumps(result,indent=2))
    (HERE/'curvature.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf8')
