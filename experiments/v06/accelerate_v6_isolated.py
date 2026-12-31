# Exact projected-space recurrence for zero further perturbations.
# Only Mz and ||z|| are needed by memory dynamics; use immutable Gram matrix.
from pathlib import Path
import time,numpy as np
R=Path(__file__).parent
src=(R/'temporal_longtail_v6.py').read_text();prefix=src[:src.index('# Independent development seeds')]
ns={'__file__':str(R/'temporal_longtail_v6.py')};exec(prefix,ns);M=ns['M'];W=ns['W'];I=ns['I'];tau=ns['tau'];N=ns['N'];G=(M@M.T).astype(np.float32)
def step_proj(x,f,p,n2,r,k,gamma):
 damp=1/(1+k*x.sum(1,keepdims=True));sim=np.maximum(p-.08,0);drive=.42*sim;rec=.55*(x[:,I]*W[None,:,:]).sum(2);local=gamma*r*np.sqrt(np.maximum(sim,0))
 a=np.maximum(0,np.tanh(.34*x+damp*(rec+drive+local)-.40*f-.10*x.mean(1,keepdims=True)))
 h=.94*f+.06*a;slow=r+(a-r)/tau[None,:]
 den=a.sum(1,keepdims=True)+.25;ap=a@G/den
 # norm and projection of the unnormalized .88*z + .20*aggregate
 q2=.88**2*n2+.20**2*(a*ap).sum(1,keepdims=True)/den+2*.88*.20*(a*p).sum(1,keepdims=True)/den
 q2=np.maximum(q2,0);scale=np.maximum(1,np.sqrt(q2));q=(.88*p+.20*ap)/scale
 return a,h,q,q2/(scale**2),slow
# Check full versus projected recurrence with matched inputs, using actual 192x384 embeddings.
x,f,z,r=ns['init'](list(range(10401,10417)));px=x.copy();pf=f.copy();pr=r.copy();p=z@M.T;n2=(z*z).sum(1,keepdims=True)
worst=0
for _ in range(80):
 x,f,z,r=ns['step'](x,f,z,r,.05,.6);px,pf,p,n2,pr=step_proj(px,pf,p,n2,pr,.05,.6)
 worst=max(worst,float(np.max(np.abs(px-x))),float(np.max(np.abs(p-z@M.T))))
print('max trajectory/projection difference',worst,flush=True);assert worst<.001,worst
# Replace isolated loop only. Continuous pulse runs retain full exact z state.
a=src.index('def isolated(');b=src.index('# Independent development seeds');func=src[a:b]
func=func.replace('x,f,z,r=init(seeds);B=len(seeds);','x,f,z,r=init(seeds);p=z@M.T;n2=(z*z).sum(1,keepdims=True);B=len(seeds);').replace('x,f,z,r=step(x,f,z,r,k,gamma)','x,f,p,n2,r=step_proj(x,f,p,n2,r,k,gamma)')
# Keep all parameter choices and seeds unchanged.
new=prefix[:prefix.index('def isolated(')]+'G=(M@M.T).astype(np.float32)\n'+Path(__file__).read_text().split('def step_proj(',1)[1].split('# Check full versus projected',1)[0].join(['def step_proj(','\n'])+func+src[b:]
(R/'temporal_longtail_v6_projected.py').write_text(new)
print('created projected version',flush=True)
