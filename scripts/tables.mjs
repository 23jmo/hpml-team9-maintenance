import fs from 'node:fs';
const d=process.env.OUTPUT||'results'; const {runs,controls}=JSON.parse(fs.readFileSync(d+'/summary.json'));const f=(v,n=3)=>v.toFixed(n),mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const matrix=(title,cols,header,rows)=>String.raw`\begin{table}[!ht]
\caption{${title}}
\centering\footnotesize
\begin{tabular}{@{}${cols}@{}}\toprule
${header}\\\midrule
${rows.map(r=>r.join(' & ')+'\\\\').join('\n')}
\bottomrule\end{tabular}
\end{table}
`;
const by=['serial','batch','reuse','workers'].map(m=>[m,runs.filter(r=>r.mode===m)]);const timing=matrix('Training loop by seed (seconds); throughput at median time','lrrrrr','Mode & 947 & 948 & 949 & Median & Steps/s',by.map(([m,a])=>{let ts=a.map(r=>r.train_s),med=ts.toSorted((a,b)=>a-b)[1];return [m,...ts.map(t=>f(t)),f(med),Math.round(131072/med)]}));
const phase=matrix('Mean phase times across three seeds (seconds)','lrrrr','Mode & Forward & Env. + IPC & Handling & GAE + PPO',by.map(([m,a])=>[m,...['inference_s','env_s','other_s','update_s'].map(k=>f(mean(a.map(r=>r[k]))))]));
const test=matrix('Held-out episodes; actions conditional on success','lrrrr','Mode & Restored & Return & Actions & Writes', [...by.map(([m,a])=>[m,a.map(r=>r.test)]),...Object.entries(controls).map(([m,v])=>[m,[v]])].map(([m,a])=>[m,a.reduce((s,r)=>s+r.wins,0)+'/'+(1472*a.length),...['ret','actions','writes'].map(k=>f(mean(a.map(r=>r[k])),2))]));
fs.writeFileSync(process.env.TABLES||'report/measurements.tex',timing+phase+test);
const repeat=JSON.parse(fs.readFileSync(d+'/replication/summary.json')).runs;
function timed(set,m){return set.filter(r=>r.mode===m).map(r=>r.script_s).sort((a,b)=>a-b)[1]}
const scriptRows=by.map(([m])=>[m[0].toUpperCase()+m.slice(1),...[runs,repeat].flatMap(s=>[f(timed(s,m)),m==='serial'?'--':f(100*(1-timed(s,m)/timed(s,'serial')),1)+'\\%'])].join(' & ')+'\\\\');
fs.writeFileSync('report/script-times.tex',scriptRows.join('\n')+'\n\\bottomrule\n');
