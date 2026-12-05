import{readdirSync as R,readFileSync as F,mkdirSync as M,writeFileSync as S}from"node:fs";
const{log:L,exp:E,min:mn,max:mx}=Math;
const med=v=>{if(!v.length)return 0;const s=v.sort((a,b)=>a-b),m=s.length>>1;
 return s.length%2?s[m]:(s[m-1]+s[m])/2};
const cl=(x,h)=>mn(h,mx(0,x));
// Log-linear fit -> [slope, fitted last log, n].
function fit(d){
 let n=0,a=0,b=0,c=0,e=0;
 d.forEach((v,i)=>{if(v>0){const y=L(v);n++;a+=i;b+=y;c+=i*i;e+=i*y}});
 const t=d.at(-1)??0;
 if(n<3)return[0,t>0?L(mx(1,t)):0,n];
 const den=n*c-a*a,s=den>0?(n*e-a*b)/den:0;
 return[s,(b-s*a)/n+s*(d.length-1),n];
}
const mult=(r,c)=>r<=.001?1:mn(c,((1+r)**30-1)/(r*30)); // capped growth mean
// Week kind: 0 none, 1 quiet, 2 normal, 3 viral.
function kind(gs){
 if(gs.length<30)return 2;
 const nd=gs[0].daily_visits.length,sl=[];
 let f=0,l=0;
 for(const g of gs){const d=g.daily_visits;
  f+=d[0]??0;l+=d[mn(nd,d.length)-1]??0;sl.push(fit(d)[0])}
 const dr=l/mx(1,f);
 if(dr<1.08&&med(sl)<-.012)return 0;
 return dr<1.3?1:dr<1.7?2:3;
}
// Logistic model (standardization folded into A and intercept).
const A=[.2803747,12.355536,18.949576,.032180256,-.13421017,-.1194394,
 -.03048661,.8117553,-2.714629,-1.6581655,10.198314];

function score(gs,wk){ // [id, logit, margin, margin2, blend]; 25k+ out
 const out=[];
 for(const g of gs){
  if(g.visits>=25000)continue;
  const d=g.daily_visits,m=med(d.slice(-7).filter(v=>v>0))||1;
  const f=fit(d),s=f[0]*(f[2]/(f[2]+3));
  const fav=g.visits>0?g.favorites/g.visits:0,se=g.avg_session_min,ds=g.days_since_release;
  const lv=E(f[1]),mg=L(mx(1,g.visits+30*lv*mult(cl(s,.18),25))/1e5);
  const r2=f[2]>=8?cl(s,.15):[0,.03,.06,.1][wk]*(1+mn(1,fav*8)*.5+mn(1,se/25)*.3);
  const mg2=L(mx(1,g.visits+30*(f[2]<8?mx(lv,m):lv)*mult(r2,20))/1e5);
  const nw=ds<=3?1:0,ft=[L(m),s,fav,se,L(ds),
   L(mx(1,1e5-g.visits)/mx(1,30*m)),mg,mg2,
   L(mx(1,mx(...d,0)/mx(1,m))),nw,nw*fav];
  let z=-1.261156;ft.forEach((x,i)=>{z+=A[i]*x});
  out.push([g.id,z,mg,mg2,0]);
 }
 return out;
}

// Weighted ranks (0 = best) by descending column, ties by id.
const tie=(a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0;
function ranks(rows,c,w){
 [...rows].sort((a,b)=>b[c]-a[c]||tie(a,b)).forEach((r,i)=>r[4]+=w*i);
}
function rank(gs){
 const wk=kind(gs),k=[0,3,5,10][wk];
 if(!k)return[];
 const rows=score(gs,wk);
 if(!rows.length)return[];
 ranks(rows,1,.5);ranks(rows,2,.2);ranks(rows,3,.3);
 return rows.sort((a,b)=>a[4]-b[4]||tie(a,b)).slice(0,k).map(r=>r[0]);
}
const ev=process.env,id=ev.MAKEFUN_INPUT_DIR??"/input";
const od=ev.MAKEFUN_OUTPUT_DIR??"/output";
const fs2=R(id).filter(f=>f.endsWith(".in")).sort();
if(!fs2.length)throw new Error("no .in file");
let ranked=[];
try{const sn=JSON.parse(F(`${id}/${fs2[0]}`,"utf8"));
 ranked=rank(Array.isArray(sn.games)?sn.games:[])}catch{}
M(od,{recursive:true});
S(`${od}/${fs2[0].slice(0,-3)}.out`,JSON.stringify({ranked})+"\n","utf8");
