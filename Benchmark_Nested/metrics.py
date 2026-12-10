"""Shared, single-event survival evaluation. No fitting on validation/test."""
import numpy as np


def strict_ctd(t, e, *, risk=None, cif=None, half_ties=False, ph_first_event=None):
    """Historical DeepHit convention: t_i<t_j, event i, strict risk_i>risk_j.
    For proportional hazards, a scalar log-risk preserves the same ordering.
    Optional half credit for equal predictions is reported separately.
    Before the first training event, a PH baseline has zero cumulative hazard;
    all predictions are equal at those times (if ph_first_event supplied).
    """
    t, e = np.asarray(t).reshape(-1), np.asarray(e).reshape(-1)
    if (risk is None) == (cif is None):
        raise ValueError('Provide exactly one of risk or cif')
    x = np.asarray(risk if risk is not None else cif)
    if len(x) != len(t) or not np.isfinite(x).all():
        raise ValueError('Invalid prediction')
    if cif is not None and (x.ndim != 2 or t.min()<0 or t.max()>=x.shape[1]):
        raise ValueError('CIF does not cover observed times')
    n = wins = ties = 0
    for i in np.flatnonzero(e == 1):
        j = np.flatnonzero(t > t[i])
        if risk is not None and ph_first_event is not None and t[i] < ph_first_event:
            ties += len(j); n += len(j); continue
        a, b = (x[i], x[j]) if risk is not None else (x[i,int(t[i])], x[j,int(t[i])])
        wins += int(np.sum(a > b)); ties += int(np.sum(a == b)); n += len(j)
    if not n: raise ValueError('No comparable pairs')
    return {'ctd': (wins + (0.5*ties if half_ties else 0))/n,
            'pairs': int(n), 'concordant': int(wins), 'prediction_ties': int(ties),
            'ctd_half_ties': (wins+0.5*ties)/n}


def km_censor(t,e):
    t=np.asarray(t); e=np.asarray(e); u=np.unique(t); g=[]; v=1.
    for a in u:
        v *= 1-np.sum((t==a)&(e==0))/np.sum(t>=a)
        g.append(v)
    return u,np.asarray(g)


def step(u,v,q,left=False,initial=1.):
    j=np.searchsorted(u,q,side='left' if left else 'right')-1
    return np.where(j<0,initial,v[np.maximum(j,0)])


def breslow(t,e,logrisk):
    """Training-only baseline cumulative hazard, with centered log risk."""
    t=np.asarray(t); e=np.asarray(e); r=np.asarray(logrisk).reshape(-1)
    center=float(r.max()); w=np.exp(r-center)
    u=np.unique(t[e==1]); h=np.cumsum([np.sum((t==a)&(e==1))/np.sum(w[t>=a]) for a in u])
    if not np.isfinite(h).all(): raise ValueError('Invalid baseline hazard')
    return u,h,center


def ph_survival(base,r,grid):
    u,h,c=base; h=step(u,h,np.asarray(grid),initial=0.)
    return np.exp(-np.exp(np.clip(np.asarray(r).reshape(-1)-c,-745,700))[:,None]*h[None,:])


def secondary(tr_t,tr_e,t,e,surv_at,*,risk=None,cif=None):
    """IPCW concordance using risk at fixed tau, and integrated Brier.
    tau and start based only on training observed times, restricted to G(t)>0.1.
    G(t-) for event contributions, G(t) for survivors; no artificial zero fill.
    Scores omitted explicitly when censoring support or comparable pairs fail.
    """
    tr_t,tr_e,t,e=map(np.asarray,(tr_t,tr_e,t,e)); u,g=km_censor(tr_t,tr_e)
    low=int(np.quantile(tr_t,.10)); high=int(np.quantile(tr_t,.80));
    safe=u[g>0.1]
    if not len(safe): return {'secondary_status':'no censoring support'}
    high=min(high,int(safe[-1]))
    if high<=low or high<=0 or step(u,g,high)<=.1: return {'secondary_status':'invalid integration interval'}
    grid=np.unique(np.linspace(low,high,101).astype(int)); tau=high
    s=np.asarray(surv_at(grid),dtype=np.float64)
    if s.shape!=(len(t),len(grid)) or not np.isfinite(s).all(): raise ValueError('Invalid survival matrix')
    if np.min(s)<-2e-5 or np.max(s)>1+2e-5: raise ValueError('Survival outside [0,1]')
    s=np.clip(s,0,1)
    gl=step(u,g,t,left=True); scores=[]
    for k,a in enumerate(grid):
        dead=(t<=a)&(e==1); alive=t>a; ga=float(step(u,g,a))
        if np.any(gl[dead]<=0) or ga<=0: return {'secondary_status':'zero censoring probability'}
        w=np.zeros(len(t)); w[dead]=1/gl[dead]; w[alive]=1/ga
        scores.append(float(np.mean(w*((t>a).astype(float)-s[:,k])**2)))
    # Uno-style IPCW with fixed risk score at tau (PH scalar or DeepHit CIF(tau)).
    score=np.asarray(risk).reshape(-1) if risk is not None else np.asarray(cif)[:,tau]
    num=den=0.
    for i in np.flatnonzero((e==1)&(t<=tau)):
        j=np.flatnonzero(t>t[i]); gi=gl[i]
        if gi<=0: continue
        w=1/gi**2; num+=w*(np.sum(score[i]>score[j])+.5*np.sum(score[i]==score[j])); den+=w*len(j)
    integrate=getattr(np,'trapezoid',None) or np.trapz
    return {'secondary_status':'ok' if den else 'no IPCW comparable pairs',
            'ipcw_c_tau':float(num/den) if den else None,'ibs':float(integrate(scores,grid)/(grid[-1]-grid[0])),
            'tau':tau,'ibs_start':int(grid[0]),'ibs_end':int(grid[-1])}
