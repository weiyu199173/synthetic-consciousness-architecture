
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}}
const N=36,G=6,S=6,T=1500,SKIP=100;
function graph(seed){
 const rand=rng(seed*911+3);
 const e=Array.from({length:N},(_,j)=>{
  const sel=[];const g=Math.floor(j/S),pos=j%S;
  for(const k of [(pos+1)%S,(pos+2)%S,(pos+5)%S])sel.push({i:g*S+k,w:.24+.12*rand()});
  for(let k=0;k<3;k++){let i;do{i=Math.floor(rand()*N)}while(i===j||sel.some(z=>z.i===i)||Math.floor(i/S)===g);sel.push({i,w:.13+.10*rand()})}
  return sel
 });return e;
}
function pulses(seed){
 const rand=rng(seed*1499+123);return Array.from({length:T},(_,t)=>({i:Math.floor(rand()*N),amp:rand()<.045?.65+.25*rand():0}));
}
const avg=v=>v.reduce((s,a)=>s+a,0)/v.length;
function sim(seed,mode,gain=.70){
 const E0=graph(seed),E=E0.map(a=>a.map(e=>({...e}))),P=pulses(seed);
 let x=Array(N).fill(0),f=x.slice(),episodes=[],duration=0,distinct=new Set(),activeTicks=0,cross=0,last=-1,peak=0,total=0,quiet=0,propagated=0,pulseCount=0,taskTicks=0,taskWins=0;
 const L=Array(N).fill(0),M=Array(N).fill(0); // available only in referenced variant
 let groupCounts=Array(G).fill(0),lastPulse=-1,isolatedPulseN=0,isolatedPulseSpread=0,window=new Set();
 let activeMask=Array(N).fill(false);
 for(let t=0;t<T;t++){
  const activeTask=t>=600&&t<900;
  const avail=mode==='reference'?E.map(es=>es.reduce((s,z)=>s+z.w,0)):null;
  const mean=avg(x);
  const prev=x;
  x=E.map((es,j)=>{
   const incoming=es.reduce((s,z)=>s+z.w*prev[z.i],0);
   const spread=gain*(mode==='reference'?incoming*Math.min(1,1.35/avail[j]):incoming);
   const stimulus=(P[t].i===j?P[t].amp:0)+(activeTask&&j===0?.28:0);
   // A: self retention, propagation, activity fatigue, global competition, nonsemantic pulses.
   // B: same equation, attention importance (short/long) and bounded propagation budget.
   const bias=mode==='reference'?.10*M[j]+.07*L[j]:0;
   return Math.max(0,Math.tanh(.34*prev[j]+spread+stimulus-.40*f[j]-.10*mean+bias));
  });
  for(let j=0;j<N;j++){
   f[j]=.94*f[j]+.06*x[j];
   if(mode==='reference'){M[j]=.83*M[j]+.17*x[j];L[j]=.997*L[j]+.003*x[j]}
   if(mode!=='frozen')for(let k=0;k<E[j].length;k++){
    const z=E[j][k],base=E0[j][k].w;
    z.w=Math.max(.025,Math.min(.55,z.w+.002*prev[z.i]*x[j]-.006*(z.w-base)));
   }
  }
  if(activeTask){taskTicks++;if(x[0]>=.20)taskWins++}
  if(t>=SKIP&&!activeTask){
   const active=x.map((v,i)=>v>=.18?i:-1).filter(i=>i>=0);
   const gs=Array.from({length:G},(_,g)=>x.slice(g*S,(g+1)*S).reduce((s,v)=>s+v,0));
   const dom=gs.indexOf(Math.max(...gs));
   total++;if(!active.length)quiet++;else{
    activeTicks++;duration++;peak=Math.max(peak,active.length);
    active.forEach(i=>distinct.add(i));groupCounts[dom]++;
    if(last!==-1&&last!==dom)cross++;last=dom;
   }
   if(!active.length&&duration){episodes.push(duration);duration=0;last=-1}
   if(P[t].amp){pulseCount++;lastPulse=t;window=new Set(active)}
   if(lastPulse>=0&&t-lastPulse<=8){active.forEach(i=>window.add(i));if(t-lastPulse===8){isolatedPulseN++;if(window.size>1)isolatedPulseSpread++}}
  } else {if(duration){episodes.push(duration);duration=0}last=-1;lastPulse=-1;}
 }
 if(duration)episodes.push(duration);
 const changes=E.flatMap((es,j)=>es.map((z,k)=>Math.abs(z.w-E0[j][k].w)));
 const entropy=groupCounts.filter(v=>v).reduce((s,v)=>{const p=v/Math.max(1,activeTicks);return s-p*Math.log2(p)},0);
 function probe(edges){
  let a=Array(N).fill(0),ff=a.slice();a[0]=.8;let v=[];
  for(let t=0;t<50;t++){
   v.push(a.slice());
   const old=a;
   a=edges.map((es,j)=>Math.max(0,Math.tanh(.34*old[j]+gain*es.reduce((s,z)=>s+z.w*old[z.i],0)-.40*ff[j]-.10*avg(old))));
   ff=ff.map((f,j)=>.94*f+.06*a[j]);
  }return v
 }
 const q=probe(E0),r=probe(E);let pathDelta=0,vis0=new Set(),vis1=new Set();
 for(let t=0;t<q.length;t++)for(let j=0;j<N;j++){pathDelta+=Math.abs(q[t][j]-r[t][j]);if(q[t][j]>=.18)vis0.add(j);if(r[t][j]>=.18)vis1.add(j)}
 return {seed,mode,activity:activeTicks/total,quiet:quiet/total,episodes:episodes.length,episodeMean:avg(episodes.length?episodes:[0]),episodeMax:Math.max(0,...episodes),coverage:distinct.size/N,dominantTransitions:cross,normalizedEntropy:entropy/Math.log2(G),peakNodes:peak,pulses:pulseCount,uninterrupted8tickPulseSpread:isolatedPulseSpread/Math.max(1,isolatedPulseN),pathWeightChange:avg(changes),weightsChangedOver001:changes.filter(v=>v>.01).length,probeDelta:pathDelta/(50*N),probeNewNodes:[...vis1].filter(i=>!vis0.has(i)).length,probeCoverageInitial:vis0.size,probeCoverageFinal:vis1.size,activeTaskNodeRetention:taskWins/taskTicks};
}
function summarize(rows){const keys=Object.keys(rows[0]).filter(k=>k!=='seed'&&k!=='mode');return Object.fromEntries(keys.map(k=>[k,Math.round(avg(rows.map(r=>r[k]))*1e5)/1e5]))}

const dev=Array.from({length:10},(_,i)=>1001+i),test=Array.from({length:20},(_,i)=>1011+i);const sweep=[.4,.5,.6,.7,.8,.9].map(g=>({gain:g,...summarize(dev.map(s=>sim(s,'independent',g)))}));const holdout=Object.fromEntries(['independent','frozen','reference'].map(mode=>[mode,test.map(s=>sim(s,mode,.70))]));console.log(JSON.stringify({sweep,holdout,summary:Object.fromEntries(Object.entries(holdout).map(([k,v])=>[k,summarize(v)]))},null,2));
