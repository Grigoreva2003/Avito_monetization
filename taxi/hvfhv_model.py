"""Finite-horizon planning and paired policy simulation using empirical trip tuples."""
import numpy as np


def load_pools(path):
    with np.load(path) as a:return {k:a[k] for k in a.files}


def arrivals(counts,normalizer,scenario,cap):
    q=np.full(np.shape(counts),scenario['base_rate'],dtype=float)
    if scenario['volume_scaled']:q*=counts/normalizer
    return np.where(counts>0,np.minimum(cap,q),0.)


def draw_model_menus(pools,c,pooled=False):
    """January-only Monte Carlo integration; sample complete records with count-weighted days."""
    hours=pools['counts'].shape[1];nz=1 if pooled else pools['counts'].shape[2]
    shape=(hours,nz,c['model_menu_samples'],c['max_menu_size'])
    result={k:np.empty(shape,dtype=np.int32 if k in ['duration','distance','destination'] else float) for k in ['duration','distance','destination','reward']}
    for h in range(hours):
        for z in range(nz):
            rng=np.random.default_rng(np.random.SeedSequence([c['model_seed'],int(pooled),h,z]))
            weight=pools['counts'][:,h,:] if pooled else pools['counts'][:,h,z:z+1]
            flat=rng.choice(weight.size,size=shape[2:],p=weight.ravel()/weight.sum())
            day=flat//weight.shape[1];origin=flat%weight.shape[1] if pooled else np.full(shape[2:],z)
            n=pools['lengths'][day,h,origin]
            idx=(rng.random(shape[2:])*n).astype(int)
            km=pools['km'][day,h,origin,idx]+c['pickup_km']
            result['duration'][h,z]=np.ceil(pools['minutes'][day,h,origin,idx]+c['pickup_minutes']).astype(int)
            result['distance'][h,z]=np.ceil(km).astype(int)
            result['destination'][h,z]=0 if pooled else pools['destination'][day,h,origin,idx]
            result['reward'][h,z]=pools['pay'][day,h,origin,idx]-c['cost_per_km_usd']*km
    return result


def solve_empirical_dp(menus,q,horizon,budget,k):
    """V[h,l,z], with independent menu integration samples; deterministic tie -> first item."""
    nz=q.shape[1];v=np.zeros((horizon+1,budget+1,nz),dtype=float)
    l=np.arange(budget+1)[None,None,:]
    for h in range(1,horizon+1):
        hour=(horizon-h)//60
        for z in range(nz):
            tau=menus['duration'][hour,z,:,:k,None]
            dist=menus['distance'][hour,z,:,:k,None]
            dest=menus['destination'][hour,z,:,:k,None]
            wait=v[h-1,:,z]
            accept=menus['reward'][hour,z,:,:k,None]+v[np.maximum(0,h-tau),np.maximum(0,l-dist),dest]
            gain=np.where((tau<=h)&(dist<=l),accept-wait,-np.inf)
            v[h,:,z]=wait+q[hour,z]*np.maximum(0,gain.max(axis=1)).mean(axis=0)
    return v


def make_fields(pools,c,month_number,replicas):
    """A policy-independent random field. First candidate is shared between K=1 and K=3."""
    days,hours,zones=pools['counts'].shape;H=c['horizon_minutes'];K=c['max_menu_size'];E=days*replicas
    shape=(E,H,zones,K)
    fields={key:np.zeros(shape,dtype=np.int16 if key in ['duration','distance','destination'] else np.int64 if key=='row_id' else float) for key in ['duration','distance','destination','reward','pay','km','row_id']}
    fields['uniform']=np.empty((E,H,zones));fields['day']=np.repeat(np.arange(days),replicas);fields['replica']=np.tile(np.arange(replicas),days)
    for e,(day,replica) in enumerate(zip(fields['day'],fields['replica'])):
        rng=np.random.default_rng(np.random.SeedSequence([c['simulation_seed'],month_number,int(day),int(replica)]))
        fields['uniform'][e]=rng.random((H,zones))
        u=rng.random((H,zones,K))
        for h in range(hours):
            sl=slice(h*60,(h+1)*60)
            for z in range(zones):
                n=pools['lengths'][day,h,z]
                if n==0:continue
                idx=(u[sl,z]*n).astype(int)
                km=pools['km'][day,h,z,idx]+c['pickup_km']
                fields['duration'][e,sl,z]=np.ceil(pools['minutes'][day,h,z,idx]+c['pickup_minutes'])
                fields['distance'][e,sl,z]=np.ceil(km)
                fields['destination'][e,sl,z]=pools['destination'][day,h,z,idx]
                fields['pay'][e,sl,z]=pools['pay'][day,h,z,idx]
                fields['km'][e,sl,z]=km
                fields['reward'][e,sl,z]=fields['pay'][e,sl,z]-c['cost_per_km_usd']*km
                fields['row_id'][e,sl,z]=pools['row_id'][day,h,z,idx]
    return fields


def simulate_batch(fields,present,c,k,method,parameters,values=None):
    """Evaluate all parameter candidates jointly, each on identical episode fields."""
    params=np.asarray(parameters,dtype=float);E=len(fields['day']);P=len(params);N=E*P
    episode=np.tile(np.arange(E),P);parameter=np.repeat(params,E)
    H=c['horizon_minutes'];B=c['distance_budget_km']
    t=np.zeros(N,dtype=int);remaining=np.full(N,B,dtype=int);zone=np.full(N,c['start_zone'],dtype=int)
    metrics={key:np.zeros(N,dtype=float) for key in ['reward','pay','rides','offers','rejected','waiting_minutes','km','pickup_minutes']}
    while True:
        active=np.flatnonzero(t<H)
        if not len(active):break
        e=episode[active];tt=t[active];zz=zone[active]
        offered=present[e,tt,zz]
        dur=fields['duration'][e,tt,zz,:k];dist=fields['distance'][e,tt,zz,:k]
        dest=fields['destination'][e,tt,zz,:k];reward=fields['reward'][e,tt,zz,:k]
        feasible=offered[:,None]&(dur>0)&(dist>0)&(dur<=H-tt[:,None])&(dist<=remaining[active,None])
        if values is not None:
            h=H-tt;zv=np.zeros_like(zz) if values.shape[2]==1 else zz
            dv=np.zeros_like(dest) if values.shape[2]==1 else dest
            cont=values[np.maximum(0,h[:,None]-dur),np.maximum(0,remaining[active,None]-dist),dv]
            wait=values[h-1,remaining[active],zv]
            score=reward+parameter[active,None]*(cont-wait[:,None]);feasible &= score>=0
        elif method=='per_minute':
            score=np.divide(reward,dur,out=np.full_like(reward,-np.inf),where=dur>0)
            feasible &= score>=parameter[active,None]
        elif method=='per_km':
            score=np.divide(reward,dist,out=np.full_like(reward,-np.inf),where=dist>0)
            feasible &= score>=parameter[active,None]
        elif method=='all':score=np.broadcast_to(-np.arange(k),(len(active),k))
        else:raise ValueError(method)
        score=np.where(feasible,score,-np.inf);choice=np.argmax(score,axis=1);take=feasible.any(axis=1)
        a=active[take];ee=e[take];ts=tt[take];zs=zz[take];pick=choice[take]
        chosen=(ee,ts,zs,pick)
        metrics['offers'][active]+=offered
        metrics['rejected'][active]+=offered&~take
        metrics['waiting_minutes'][active[~take]]+=1
        t[active[~take]]+=1
        if len(a):
            t[a]+=fields['duration'][chosen];remaining[a]-=fields['distance'][chosen]
            zone[a]=fields['destination'][chosen]
            for key in ['reward','pay','km']:metrics[key][a]+=fields[key][chosen]
            metrics['rides'][a]+=1;metrics['pickup_minutes'][a]+=c['pickup_minutes']
    metrics['distance_rounded']=B-remaining
    metrics['passenger_minutes']=H-metrics['waiting_minutes']-metrics['pickup_minutes']
    metrics['income_per_hour']=metrics['reward']/(H/60)
    metrics['time_violation']=np.maximum(t-H,0)
    metrics['distance_violation']=np.maximum(-remaining,0)
    return {key:value.reshape(P,E) for key,value in metrics.items()}


def presence(fields,pools,c,scenario,normalizer):
    q=arrivals(pools['counts'],normalizer,scenario,c['arrival_cap'])
    day=fields['day'][:,None,None];hour=np.arange(c['horizon_minutes'])[None,:,None]//60;z=np.arange(len(c['boroughs']))[None,None,:]
    return fields['uniform']<q[day,hour,z]
