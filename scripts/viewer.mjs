import fs from 'node:fs';
import {execFileSync} from 'node:child_process';
const clean=fs.readFileSync('docs/index.html','utf8');
for(const dir of ['results','results/replication']){
 execFileSync(process.execPath,['scripts/records.mjs'],{env:{...process.env,OUTPUT:dir}});
 const source=JSON.parse(fs.readFileSync(dir+'/summary.json'));
 const isRep=dir.includes('replication');const dest=isRep?'replication.html':'index.html';
 let page=clean;
 const extra=`<section class="panel" id="medians" style="margin-bottom:20px"><div class="spread"><h2>${isRep?'Replication':'Primary series'} · loop times</h2><a href="${isRep?'index.html':'replication.html'}" style="color:#155850;text-decoration:underline">Open ${isRep?'primary series':'replication'}</a></div><div class="scroll"><table><thead><tr><th>Mode</th><th>947 (s)</th><th>948 (s)</th><th>949 (s)</th><th>Median (s)</th><th>Steps/s</th><th>Script (s)</th></tr></thead><tbody>${['serial','batch','reuse','workers'].map(m=>{const rs=source.runs.filter(r=>r.mode===m);const ts=rs.map(r=>r.train_s);const med=ts.toSorted((a,b)=>a-b)[1];return `<tr><td>${m==='serial'?'Serial · baseline':m+' · optimized'}</td>${[...ts,med].map(v=>`<td>${v.toFixed(3)}</td>`).join('')}<td>${Math.round(131072/med).toLocaleString('en-US')}</td><td>${rs.map(r=>r.script_s).sort((a,b)=>a-b)[1].toFixed(3)}</td></tr>`}).join('')}</tbody></table></div><p class="hint">Script median includes setup, warm-up, validation and logging. Steps/s uses the median loop time.<br>FP32 · 16,153 parameters · 161 → 64 → 64 · Adam 0.0005 · 3 epochs · minibatch 128 · CPU only. <a style="text-decoration:underline" href="${isRep?'repeat-training':'training'}.html">Training loss and throughput by update</a></p></section>`;
 page=page.replace('<div class="board">',extra+'<div class="board">');
 if(isRep){page=page.replace(/(<script type="application\/json" id="summary">).*?(<\/script>)/s,(_,start,end)=>start+JSON.stringify(source).replaceAll('<','\\u003c')+end).replace('href="training.html"','href="repeat-training.html"');}
 for(const root of ['docs','results/dashboard']){
  fs.writeFileSync(root+'/'+dest,page);
  if(isRep)fs.writeFileSync(root+'/repeat-training.html',fs.readFileSync(dir+'/dashboard/training.html','utf8').replace('href="index.html"','href="replication.html"'));
 }
}

fs.writeFileSync('results/replication/dashboard/index.html',fs.readFileSync('docs/replication.html','utf8').replaceAll('href="repeat-training.html"','href="training.html"').replaceAll('href="index.html"','href="../../dashboard/index.html"'));
