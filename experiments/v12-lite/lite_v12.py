"""V12-lite: deterministic retrieval plus independent sparse latent hints.
No learned modification of archived evidence. A real language model consumes packets.
"""
import numpy as np

def unit(v):
    return v / max(float(np.linalg.norm(v)),1e-12)

def state_step(z, observation, rng, decay=.72, noise=.06):
    # Noise contains no words or external task; state is not a factual claim.
    return unit(decay*z+(1-decay)*observation+noise*unit(rng.normal(size=len(z))))

def stable_top(scores, limit, exclude=()):
    banned=set(exclude)
    return [int(i) for i in np.argsort(-scores,kind='stable') if int(i) not in banned][:limit]

def raw_route(M,q,k=6):
    return stable_top(M@q,k)

def static_route(M,joint,k=6):
    return stable_top(M@joint,k)

def lite_route(M,q,z,k=6,keep=3):
    # Primary evidence is identical to the first keep raw results.
    # One local candidate pool, no recurrence or graph evolution.
    primary=raw_route(M,q,keep)
    pool=stable_top(M@unit(.45*q+.55*z),24,primary)
    scores=.55*(M[pool]@q)+.45*(M[pool]@z)
    return primary+[pool[i] for i in np.argsort(-scores,kind='stable')[:k-keep]]
