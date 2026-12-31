export function analyze(oof,clinical,spectral,reference,model='ridge'){
let seed=20261223
const rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296)
const sum=a=>a.reduce((x,y)=>x+y,0),avg=a=>sum(a)/a.length
const sort=a=>a.slice().sort((x,y)=>x-y),q=(a,p)=>{const v=sort(a),j=(a.length-1)*p;return p===.5?(v[Math.floor(j)]+v[Math.ceil(j)])/2:v[Math.floor(j)]}
const csv=s=>s.trim().split(/\r?\n/).map(l=>l.split(','))
const index=s=>{
 const [h,...rows]=csv(s),m=new Map(rows.map(([id,...x])=>[id,x]))
 if(m.size!==210||rows.length!==210||rows.some(x=>x.length!==h.length))throw Error('membership')
 return m
}
const c=index(clinical),s=index(spectral),ref=index(reference),names=csv(oof)[0].slice(1)
const features=['delta','theta','alpha','beta','theta_alpha','slow_fast','peak','mean_freq']
if(csv(spectral)[0].slice(1).some((k,i)=>k.split('__')[1]!==['log_rel_delta','log_rel_theta','log_rel_alpha','log_rel_beta','log_alpha_theta','log_slow_fast','alpha_peak_freq','mean_freq'][i%8]))throw Error('feature order')
const data=Array.from(index(oof),([id,row])=>{
 const [fold,cohort,y,b,e]=row,[age,sex,motor,missing]=c.get(id)
 if(!ref.get(id).slice(0,4).every((v,i)=>v===row[i]||+v===+row[i]))throw Error('alignment')
 const a=Object.fromEntries(names.map((k,i)=>[k,+row[i]]))
 const r=y-b,m=a[model]-b,before=Math.abs(r),after=Math.abs(y-a[model])
 const x=s.get(id).map(Number)
 if(x.length!==160||![r,m,...x,...row.slice(2).map(Number)].every(Number.isFinite))throw Error('numeric')
 const z=Object.fromEntries(features.map((k,j)=>[k,q(x.filter((_,i)=>i%8===j).map(v=>j<6?Math.exp(j===4?-v:v):v),.5)/2+sort(x.filter((_,i)=>i%8===j).map(v=>j<6?Math.exp(j===4?-v:v):v))[10]/2]))
 return {...a,...z,fold,cohort,age:+age,sex:+sex,motor:+missing?NaN:+motor,r,m,magnitude:Math.abs(m),before,after,g:before-after,eerr:Math.abs(y-e)}
})
const groups=k=>[...new Set(data.map(d=>d[k]))].sort().map(v=>[k+'_'+v,data.filter(d=>d[k]===v)])
const cohorts=[['all',data],...groups('cohort')],folds=groups('fold')
if(folds.length!==5||folds.some(([,a])=>a.length!==42)||cohorts.length!==3)throw Error('split')
const comparisons=[],subgroups=[],associations=[],mechanism=[],profile=[]
function paired(out,group,a,u,v){
 if(a.length<20)return
 const x=a.map(d=>Math.abs(d.y_true-d[u])),y=a.map(d=>Math.abs(d.y_true-d[v]))
 const g=x.map((t,i)=>t-y[i]),n=g.length,delta=avg(g),sd=Math.sqrt(sum(g.map(t=>(t-delta)**2))/(n-1))
 let count=0,boot=[]
 for(let i=0;i<10000;i++){
  let t=0,w=0
  for(let j=0;j<n;j++){t+=g[Math.floor(rand()*n)];w+=rand()<.5?g[j]:-g[j]}
  boot.push(t/n)
  if(Math.abs(w)>=Math.abs(sum(g))-1e-12)count++
 }
 out.push({group,u,v,n,mae0:avg(x),mae1:avg(y),delta,pct:100*delta/avg(x),dz:delta/sd,median:q(g,.5),lo:q(boot,.025),hi:q(boot,.975),p:(count+1)/10001,improved:g.filter(t=>t>0).length,ties:g.filter(t=>t===0).length,p10:q(g,.1),p90:q(g,.9)})
}
for(let [group,a] of cohorts){
 const models=[...new Set(['clinical','eeg','ridge','fixed','fixed_group',model])]
 models.forEach((v,i)=>models.slice(0,i).forEach(u=>paired(comparisons,group,a,u,v)))
}
for(let [group,a] of [...folds,...groups('sex')])paired(subgroups,group,a,'clinical',model)
for(let k of ['age','motor','y_true','before','clinical','theta_alpha','r']){
 let cut=k==='r'?0:q(data.map(d=>d[k]).filter(Number.isFinite),.5)
 for(let high of [false,true]){
  const a=data.filter(d=>Number.isFinite(d[k])&&(high?d[k]>cut:d[k]<=cut))
  paired(subgroups,k+(high?'>':'<=')+cut,a,'clinical',model)
  if(a.length>=20)mechanism.push({k,high,cut,n:a.length,r:avg(a.map(d=>d.r)),m:avg(a.map(d=>d.m)),abs_m:avg(a.map(d=>d.magnitude)),direction:a.filter(d=>d.r*d.m>0).length/a.length,g:avg(a.map(d=>d.g))})
 }
}
for(let k of ['age','sex','motor','before','eerr',...features]){
 const cut=q(data.map(d=>d.g),.75)
 for(let high of [false,true]){
 let x=data.filter(d=>(d.g>cut)===high).map(d=>d[k]).filter(Number.isFinite)
 profile.push({k,high,cut,n:x.length,mean:avg(x),median:q(x,.5)})
 }
}
function corr(x,y){
 const n=x.length,order=z=>Array.from(z.keys()).sort((i,j)=>z[i]-z[j]),ox=order(x),oy=order(y)
 const w=new Int32Array(n),a=new Float64Array(n),b=new Float64Array(n)
 function rank(z,o,r){
 let t=0
 for(let i=0;i<n;){let j=i,h=0;while(j<n&&z[o[i]]===z[o[j]])h+=w[o[j++]]
 while(i<j)r[o[i++]]=t+(h-n)/2
 t+=h}
 }
 function rho(){
 rank(x,ox,a);rank(y,oy,b)
 let xx=0,yy=0,xy=0
 for(let i=0;i<n;i++){xx+=w[i]*a[i]*a[i];yy+=w[i]*b[i]*b[i];xy+=w[i]*a[i]*b[i]}
 return xy/Math.sqrt(xx*yy)
 }
 w.fill(1)
 const r=rho(),boot=[],den=Math.sqrt(sum(a.map(v=>v*v))*sum(b.map(v=>v*v)))
 let hits=0
 for(let t=0;t<10000;t++){
  let h=0
  for(let i=n-1;i>0;i--){let j=Math.floor(rand()*(i+1)),v=b[i];b[i]=b[j];b[j]=v}
  for(let i=0;i<n;i++)h+=a[i]*b[i]
  if(Math.abs(h)>=Math.abs(r)*den-1e-8)hits++
 }
 for(let t=0;t<10000;t++){
 w.fill(0);for(let i=0;i<n;i++)w[Math.floor(rand()*n)]++
 boot.push(rho())
 }
 return {n,r,lo:q(boot,.025),hi:q(boot,.975),p:(hits+1)/10001}
}
for(let [group,a] of cohorts)for(let k of [...features,'age','motor','before','eerr','clinical']){
 const b=a.filter(d=>Number.isFinite(d[k]))
 for(let target of features.includes(k)?['y_true','r','m','magnitude','g']:['g','m']){
 associations.push({group,k,target,...corr(b.map(d=>d[k]),b.map(d=>d[target]))})
 }
}
for(let rows of [comparisons.filter(d=>d.group==='all'),comparisons.filter(d=>d.group!=='all'),subgroups,associations]){
 let last=0
 rows.slice().sort((a,b)=>a.p-b.p).forEach((d,i)=>d.holm=last=Math.max(last,Math.min(1,(rows.length-i)*d.p)))
}
return {comparisons,subgroups,associations,mechanism,profile}
}
import fs from 'node:fs'
import {pathToFileURL} from 'node:url'
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href){
 const [o,c,s,r,out,model]=process.argv.slice(2)
 const result=analyze(...[o,c,s,r].map(p=>fs.readFileSync(p,'utf8')),model)
 fs.mkdirSync(out)
 for(const [name,rows] of Object.entries(result)){
 const lines=[Object.keys(rows[0]),...rows.map(row=>Object.values(row).map(x=>typeof x==='number'?+x.toFixed(8):x))]
 fs.writeFileSync(out+'/'+name+'.csv',lines.map(row=>row.join(',')).join('\n')+'\n')
 }
}
