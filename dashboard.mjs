// Run from the project root: node dashboard.mjs. No network or build tools needed.
import { readFile, mkdir, writeFile } from 'node:fs/promises';

const data = JSON.parse(await readFile('results/summary.json', 'utf8'));
if (!data.meta || !data.controls || !data.runs?.length || !data.runs.some(r => r.mode === data.selected)) {
  throw new Error('Expected metadata, controls and at least one run of the selected mode in results/summary.json');
}
// Do not let text from the machine description terminate the JSON script element.
const payload = JSON.stringify(data).replaceAll('<', '\\u003c');
const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Team 9 | Faster Reinforcement Learning for a Simulated Maintenance Agent</title>
<style>
:root{--ink:#152f31;--sub:#54696b;--green:#006954;--line:#dce4e1;--wash:#f3f6f4;--mint:#e1f4eb;--paper:#fff;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}html{scroll-padding-top:18px}body{margin:0;color:var(--ink);background:var(--wash);font:14px/1.48 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}button,select,summary,a{font:inherit;color:inherit;cursor:pointer}button,select{background:white;border:1px solid var(--line);border-radius:8px;padding:7px 11px}button:hover,select:hover{border-color:var(--green)}button,summary,select{font-size:13px;font-weight:550}a{text-decoration:none}a:hover{color:var(--green);text-decoration:underline}button:focus-visible,select:focus-visible,a:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:3px solid #1d8dd5;outline-offset:3px}h1,h2,h3,p{margin:0}h1{font-size:clamp(29px,3.55vw,46px);line-height:1.09;letter-spacing:-.043em;font-weight:660;max-width:825px;text-wrap:balance}h2{font-size:20px;letter-spacing:-.028em;line-height:1.28;font-weight:650}h3{font-size:15px;letter-spacing:-.01em}small,.hint,.sub{color:var(--sub);font-size:13px}.hint{font-size:12px;line-height:1.5}.sub{margin-top:5px}.wrap{max-width:1360px;margin:auto;padding-inline:clamp(16px,4vw,60px)}.row,.spread,nav,.brand,.controls,.key{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.spread{justify-content:space-between}.top{background:white;border-bottom:1px solid var(--line)}.top .wrap{min-height:68px}.brand{font-weight:690;font-size:16px;gap:10px;letter-spacing:-.02em}.brand small{font-weight:500;letter-spacing:0;border-left:1px solid var(--line);padding-left:12px;margin-left:4px}nav{gap:26px;font-size:13px;color:var(--sub);font-weight:550}.download{position:relative}summary{list-style:none}summary::-webkit-details-marker{display:none}.download summary{color:#fff;background:var(--ink);padding:9px 14px;border-radius:8px;display:flex;align-items:center;gap:9px}.download summary:hover{background:var(--green)}.menu{position:absolute;z-index:5;right:0;top:calc(100% + 6px);width:218px;background:white;border:1px solid #bfceca;padding:6px;border-radius:10px}.menu button{display:block;width:100%;text-align:left;border:none;color:var(--ink);padding:10px}.menu button:hover{background:var(--mint)}
.hero{padding-block:34px 24px}.kicker{color:var(--green);font:600 12px/1.5 var(--mono);letter-spacing:.055em;margin-bottom:12px}.meta{margin-top:17px;display:flex;flex-wrap:wrap;column-gap:20px;row-gap:6px;color:var(--sub);font-size:13px}.meta b{color:var(--ink);font-weight:650}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-radius:16px;background:#113c39;color:white;padding:22px 0}.stats article{padding:0 clamp(16px,2.1vw,32px);border-left:1px solid #38605b}.stats article:first-child{border:none}.stats span,.stats small{color:#c3dad5;font-size:13px;display:block}.stats strong{display:block;font-size:clamp(25px,2.7vw,37px);letter-spacing:-.04em;line-height:1.2;font-weight:600;margin:6px 0}.stats article:first-child strong{color:#99edc7}.stats small{font-size:12px}.board{display:grid;grid-template-columns:minmax(0,1.52fr) minmax(390px,1fr);gap:18px;margin-top:18px}.panel{background:var(--paper);border:1px solid var(--line);border-radius:16px;min-width:0;padding:clamp(16px,1.9vw,26px)}section.panel{margin-top:18px}.controls{gap:8px}.segment{display:inline-flex;background:var(--wash);border-radius:8px;padding:3px;gap:1px}.segment button{background:transparent;padding:5px 10px;color:var(--sub);border-color:transparent;border-radius:6px;font-size:12px}.segment button[aria-pressed=true]{background:white;border-color:#cddad6;color:var(--ink)}.compact{font-size:12px;padding:7px 8px;max-width:100%}.toolbar{margin-top:17px}.key{gap:4px}.key button{border:1px solid transparent;display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--ink);padding:5px 7px}.key button:hover,.key button[aria-pressed=true]{background:var(--wash);border-color:var(--line)}.symbol{width:12px;height:12px;flex:none;vertical-align:-1px}.plot{position:relative;margin:8px 0 7px;touch-action:pan-y}.plot>svg{display:block;overflow:visible}.plot text{fill:var(--sub);font-size:11px}.tip{position:absolute;pointer-events:none;background:#123634;color:white;max-width:200px;border-radius:9px;padding:10px 12px;font-size:12px;z-index:1}.tip div{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:4px}.tip small{font-size:11px;color:#c5dcd5}.tip span{display:inline-flex;align-items:center;gap:6px}.tip .symbol{background:#fff;border-radius:3px}.legend{display:flex;gap:8px 15px;flex-wrap:wrap;font-size:12px;color:var(--sub);margin:19px 0 15px}.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:0}.barrow{display:block;width:100%;border:1px solid transparent;padding:8px 10px;margin-bottom:3px;text-align:left}.barrow[aria-pressed=true]{background:#f4f8f6;border-color:#cadbd5}.barrow strong{font-weight:620}.track{display:flex;height:15px;border-radius:4px;overflow:hidden;background:var(--wash);margin-top:7px}.track i{display:block}.timedetail{border-top:1px solid var(--line);margin:12px 0 8px;padding-top:13px}.times{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px;margin-top:8px}.times small{font-size:11px;display:block}.times strong{font-size:13px;font-weight:600}.scroll{overflow-x:auto;margin-top:17px;scrollbar-width:thin}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}th,td{text-align:right;border-bottom:1px solid #e6ece9;padding:12px 14px}th:first-child,td:first-child{text-align:left}thead th{font-weight:550;font-size:12px;color:var(--sub);background:#f5f8f6}tbody th{font-weight:570}tbody tr:last-child>*{border-bottom:none}tbody tr.featured{background:#edf9f3}.tag{display:inline-block;margin-left:8px;font-size:11px;padding:2px 7px;background:#d6f1e4;color:#005942;border-radius:5px;font-weight:600}.rate{display:inline-block;background:#e6eeea;width:clamp(64px,12vw,165px);height:8px;vertical-align:1px;margin-right:12px;border-radius:3px;overflow:hidden}.rate i{display:block;height:100%}.num{display:inline-block;min-width:54px}.sep>*{border-top:2px solid #ccd9d4}.foot{margin-top:13px}.inspect{background:transparent;border:none;color:var(--green);font-weight:600;font-size:13px;padding:3px 0}.inspect:hover{text-decoration:underline}.detail td{white-space:normal;text-align:left;background:#f6faf8;padding:18px}.rundetail{display:grid;grid-template-columns:1fr 1fr;gap:24px}.rundetail .times{margin:10px 0 17px}.rundetail p{margin:6px 0}.mini{min-width:0}.mini .plot{height:185px;contain:inline-size}.inspect::after{content:"+";padding-left:9px}.inspect[aria-expanded=true]::after{content:"−"}.barrow .spread{pointer-events:none}.plot>svg text{paint-order:stroke;stroke:white;stroke-width:3px;stroke-linejoin:round}.note{margin:23px 0 32px;padding:0 4px;display:grid;grid-template-columns:1fr 1fr;gap:24px}.note p{margin-top:7px;color:var(--sub);font-size:13px;overflow-wrap:anywhere}.note b{font-weight:600;color:var(--ink)}.axisnote{min-height:36px}.empty{padding:40px 10px;color:var(--sub)}
@media(max-width:1020px){.board{grid-template-columns:1fr}.stats article{padding:0 16px}.top nav{gap:16px}.times small{font-size:12px}}
@media(max-width:760px){.top nav a{display:none}.top .wrap{min-height:59px}.hero{padding-block:23px 19px}.stats{grid-template-columns:1fr 1fr;row-gap:21px;padding:18px 0}.stats article:nth-child(odd){border:none}.stats small{font-size:11px}.meta{column-gap:14px}.board,section.panel{margin-top:13px}.board{gap:13px}.note{grid-template-columns:1fr}.scroll{margin-inline:-6px}th,td{padding:11px 9px}.rundetail{grid-template-columns:minmax(0,1fr);width:min(100%,calc(100vw - 98px));position:sticky;left:12px;gap:14px}.rundetail .times{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:10px}.stats span{font-size:12px}.key{gap:0}.key button{padding:6px 5px}.controls{gap:6px}.panel{padding:16px}.toolbar{gap:8px}.detail td{padding:12px}.rate{width:58px}.times{gap:4px}.times small{font-size:11px}.times strong{font-size:12px}}
@media(max-width:480px){.brand small{display:none}.stats article{padding:0 12px}.stats strong{font-size:24px}.legend{gap:6px 11px}.segment button{padding:6px 8px}.times .swatch{width:7px;height:7px;margin-right:4px}.times small{font-size:10px}.compact{min-height:35px}.panel{padding:14px}.hint{font-size:11.5px}.key button{padding-inline:4px}.key .symbol{width:10px}.key button{gap:4px}.barrow{padding-inline:6px}.plot text{font-size:10px}}
@media(prefers-reduced-motion:no-preference){.trace{animation:reveal .65s ease-out}@keyframes reveal{from{opacity:.15}to{opacity:1}}}
@media print{body{background:white}.download,nav,.controls{display:none}.stats,.track,.rate,.swatch{print-color-adjust:exact;-webkit-print-color-adjust:exact}.panel{break-inside:avoid}.scroll{overflow:visible}th,td{padding:7px 4px;font-size:10px}}
</style>
</head>
<body>
<header class="top"><div class="wrap spread"><div class="brand"><svg width="31" height="31" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="#113c39"/><path d="M6 22h6v-6h7v-6h7" stroke="#a1f2cf" stroke-width="2.5" fill="none"/><circle cx="25" cy="10" r="2.4" fill="#fff"/></svg>Team 9 <small>Experiment log</small></div>
<nav><a href="training.html">Training</a><a href="#validation">Validation</a><a href="#timing">Timing</a><a href="#test">Test results</a><a href="#runs">Runs</a>
<details class="download"><summary><svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M8 1v9M4.5 6.5 8 10l3.5-3.5M2 10v4h12v-4"/></svg>Export data</summary><div class="menu"><button data-file="runs">Run metrics · CSV</button><button data-file="validation">Validation samples · CSV</button><button data-file="test">Test &amp; controls · CSV</button><button data-file="summary">Full summary · JSON</button></div></details></nav></div></header>
<main class="wrap">
<div class="hero"><p class="kicker">Team 9 · Final draft / CPU PPO</p><h1>Faster Reinforcement Learning for a Simulated Maintenance Agent</h1><div id="meta" class="meta"></div></div>
<div class="stats" id="stats"></div>
<div class="board">
<article class="panel" id="validation"><div class="spread"><h2>Validation curves</h2><div class="segment" id="metric" role="group" aria-label="Validation metric"><button data-value="success">Success</button><button data-value="ret">Return</button></div></div>
<div class="spread toolbar"><div class="controls"><div class="segment" id="axis" role="group" aria-label="Horizontal axis"><button data-value="steps">Steps</button><button data-value="seconds">Time</button></div><select class="compact" id="seed" aria-label="Validation seed"></select></div><div class="key" id="key" role="group" aria-label="Highlight a mode"></div></div>
<div id="plot" class="plot" tabindex="0" aria-label="Validation chart. Use the left and right arrow keys to inspect checkpoints."></div><p class="hint axisnote" id="caption"></p></article>
<article class="panel" id="timing"><h2>Training time by phase</h2><p class="sub">Mean seconds per run. Choose a bar for the split.</p><div id="timingKey" class="legend"></div><div id="bars"></div><div class="timedetail" id="split" aria-live="polite"></div><p class="hint">Loop only. Setup and validation are excluded.</p></article>
</div>
<section class="panel" id="test"><div class="spread"><div><h2>Test results vs. controls</h2><p class="sub">Mean of run metrics for each trained policy, alongside the supplied controls.</p></div><button data-file="test">Export test CSV</button></div><div class="scroll" tabindex="0" aria-label="Test results comparison"><table><thead><tr><th>Policy</th><th>Success</th><th>Mean return</th><th>Actions / success</th><th>Invalid rate</th></tr></thead><tbody id="testRows"></tbody></table></div><p class="hint foot">Actions count only successful episodes. A dash means no value was available. These synthetic outcomes do not measure diagnostic skill.</p></section>
<section class="panel" id="runs"><div class="spread"><div><h2>Run explorer <span class="tag" id="count"></span></h2><p class="sub">Open a run to inspect its checkpoints, test scores and time split.</p></div><div class="controls"><select class="compact" id="mode" aria-label="Filter runs by mode"></select><select class="compact" id="order" aria-label="Sort runs"><option value="mode">By mode &amp; seed</option><option value="time">Fastest first</option><option value="test">Highest test success</option></select><button data-file="runs">All runs CSV</button></div></div>
<div class="scroll" tabindex="0" aria-label="Training runs"><table><thead><tr><th>Run / seed</th><th>Loop</th><th>Setup</th><th>Test return</th><th>Test success</th><th>Parent MiB</th><th>Worker MiB</th></tr></thead><tbody id="runRows"></tbody></table></div><p class="hint foot">Parent RSS is parent-only. Worker memory is the largest individual worker peak, not a simultaneous total. Non-worker runs have no child process.</p></section>
<footer class="note"><div><h3>Mode definitions</h3><div id="methods"></div></div><div><h3>Measurement notes</h3><p id="hardware"></p><p>Step budget = updates × batch size × horizon. Selection uses the lowest median loop time among nonserial modes within two percentage points of serial validation success or better. Means weight runs equally and omit missing values.</p><p>The blind sweep covers all faults within 12 actions. Success alone does not establish diagnostic skill.</p></div></footer>
</main>
<script type="application/json" id="summary">${payload}</script>
<script>(${dashboard.toString()})();</script>
</body></html>`;
await mkdir('docs', { recursive: true });
await writeFile('docs/index.html', html);
await mkdir('results/dashboard',{recursive:true});
await writeFile('results/dashboard/index.html',html);
await writeFile('docs/training.html',await readFile('results/dashboard/training.html'));
console.log('Generated docs/index.html for ' + data.runs.length + ' runs.');

// Serialized into the generated page. All data and rendering stay local.
function dashboard() {
  'use strict';
  const $ = id => document.getElementById(id);
  const source = JSON.parse($('summary').textContent);
  const {meta, runs, controls, selected} = source;
  const budget = meta.updates * meta.batch * meta.horizon;
  const modes = {
    serial: ['Serial', '#596980', `${meta.batch} singleton calls per tick`, '<circle cx="6" cy="6" r="4.6"/>'],
    batch: ['Batch', '#007d67', 'One batched call per tick', '<rect x="1.5" y="1.5" width="9" height="9" rx="1"/>'],
    reuse: ['Reuse', '#8951bd', 'One batch with reused buffers', '<path d="M6 0 12 6 6 12 0 6Z"/>'],
    workers: ['Workers', '#c2581d', 'One batch with two simulator processes over pipes, no buffer reuse', '<path d="M6 0 12 11 0 11Z"/>']
  };
  const parts = [ ['inference_s','Inference','#097968'], ['env_s','Simulator','#74cbb2'], ['other_s','Other','#a7b6c1'], ['update_s','Update','#415b85'] ];
  const ids = Object.keys(modes).filter(m => runs.some(r => r.mode === m));
  const group = Object.fromEntries(ids.map(m => [m, runs.filter(r => r.mode === m)]));
  const symbol = m => `<svg class="symbol" viewBox="0 0 12 12" aria-hidden="true" fill="${modes[m][1]}">${modes[m][3]}</svg>`;
  const swatch = color => `<i class="swatch" style="background:${color}"></i>`;
  const finite = Number.isFinite;
  const mean = values => {
    const valid = values.filter(finite);
    return valid.length ? valid.reduce((a,b) => a+b, 0) / valid.length : null;
  };
  const fmt = (n, digits=2) => finite(n) ? n.toLocaleString('en-US', {maximumFractionDigits:digits, minimumFractionDigits:digits}) : '–';
  const pct = n => finite(n) ? fmt(n * 100, 1) + '%' : '–';
  const dur = n => finite(n) ? fmt(n, n > 0 && n < 0.1 ? 3 : 2) + ' s' : '–';
  const sec = m => mean((group[m] || []).map(r => r.train_s));
  const scoreKeys = ['success','ret','actions','invalid'];
  const avgScores = m => Object.fromEntries(scoreKeys.map(k => [k, mean(group[m].map(r => r.test?.[k]))]));
  const median = (m,k) => group[m].map(r=>r[k]).sort((a,b)=>a-b)[1];
  const selectedTime = median(selected,'train_s');
  const seeds = [...new Set(runs.map(r => r.seed))].sort((a,b) => a-b);
  $('meta').innerHTML = [[runs.length,'runs'],[seeds.length,seeds.length === 1 ? 'seed' : 'seeds'],[meta.updates,'updates'],[meta.batch,'batch size'],[meta.horizon,'horizon'],[budget,'steps per run']].map(([n, label]) => `<span><b>${fmt(n,0)}</b> ${label}</span>`).join('');
  $('stats').innerHTML = [
    ['Validation selection', modes[selected][0], 'Fastest eligible median'],
    ['Median loop time', fmt(selectedTime,3)+' s', modes[selected][0] + ' · training only'],
    ['Median script time', fmt(median(selected,'script_s'),3)+' s', modes[selected][0] + ' · includes setup'],
    ['Mean test success', fmt(100*avgScores(selected).success,2)+'%', `${modes[selected][0]} · return ${fmt(avgScores(selected).ret)}`]
  ].map(([label,value,note]) => `<article><span>${label}</span><strong>${value}</strong><small>${note}</small></article>`).join('');
  $('methods').innerHTML = ids.map(m => `<p>${symbol(m)} <b>${modes[m][0]}.</b> ${modes[m][2]}.</p>`).join('');
  $('hardware').textContent = `Hardware: ${meta.hardware}`;
  const timeFields = obj => `<div class="times">${parts.map(([k,label,c]) => `<div><small>${swatch(c)}${label}</small><strong>${dur(obj[k])}</strong></div>`).join('')}</div>`;
  const timing = Object.fromEntries(ids.map(m => [m, Object.fromEntries(parts.map(([k]) => [k,mean(group[m].map(r => r[k]))]))]));
  const maxSec = Math.max(.000001, ...ids.map(m => sec(m)), ...ids.map(m => Object.values(timing[m]).reduce((a,b) => a + Math.max(0,b),0)));
  $('timingKey').innerHTML = parts.map(([,label,c]) => `<span>${swatch(c)}${label}</span>`).join('');
  $('bars').innerHTML = ids.map(m => `<button class="barrow" data-mode="${m}"><span class="spread"><span>${symbol(m)} ${modes[m][0]}</span><strong>${dur(sec(m))}</strong></span><span class="track">${parts.map(([k,label,c]) => `<i title="${label}: ${dur(timing[m][k])}" style="background:${c};width:${100*Math.max(0,timing[m][k])/maxSec}%"></i>`).join('')}</span></button>`).join('');
  function split(m) {
    for (const b of $('bars').children) b.setAttribute('aria-pressed', b.dataset.mode === m);
    $('split').innerHTML = `<h3>${modes[m][0]} breakdown</h3>${timeFields(timing[m])}`;
  }
  for (const b of $('bars').children) b.onclick = () => split(b.dataset.mode);
  split(selected);

  // Aggregate at matching step budgets, not by array position or rounded time bins.
  function curves(records) {
    const bins = new Map();
    for (const r of records) for (const p of r.curve || []) {
      if (!bins.has(p.steps)) bins.set(p.steps, []);
      bins.get(p.steps).push(p);
    }
    return [...bins].sort(([a],[b]) => a-b).map(([steps,points]) => ({steps,
      seconds: mean(points.map(p => p.seconds)), success: mean(points.map(p => p.success)), ret: mean(points.map(p => p.ret))
    }));
  }
  let metric = 'success', axis = 'steps', focus = null;
  $('seed').innerHTML = '<option value="all">Seed mean</option>' + seeds.map(s => `<option value="${s}">Seed ${s}</option>`).join('');
  $('key').innerHTML = ids.map(m => `<button data-mode="${m}" title="Highlight ${modes[m][0]}; click again to reset">${symbol(m)}${modes[m][0]}</button>`).join('');
  for (const b of $('key').children) b.onclick = () => {focus = focus === b.dataset.mode ? null : b.dataset.mode; draw();};
  for (const b of $('metric').children) b.onclick = () => {metric=b.dataset.value; draw();};
  for (const b of $('axis').children) b.onclick = () => {axis=b.dataset.value; draw();};
  $('seed').onchange = () => {focus=null; draw();};
  const niceStep = n => {
    const base = 10 ** Math.floor(Math.log10(n || 1));
    return ([1,2,2.5,5,10].find(x => x * base >= n) || 10) * base;
  };
  function plot(el, series, xKey, yKey, active, mini=false) {
    const w=el.clientWidth, h=mini?185:278, left=w<380?40:48, right=w-19, top=17, bottom=h-47;
    if (!w) return;
    const all = series.flatMap(s => s.points);
    if (!all.length) { el.innerHTML='<p class="empty">No validation checkpoints recorded.</p>'; el.onpointermove=el.onpointerdown=el.onkeydown=null; return; }
    const rate=yKey==='success', steps=xKey==='steps';
    let xmax=Math.max(0,...all.map(p => p[xKey])) || 1;
    const dx=niceStep(xmax / Math.max(2,Math.floor((right-left)/70)));
    const yValues=all.map(p => p[yKey]);
    let low=rate?0:Math.min(...yValues), high=rate?1:Math.max(...yValues);
    if (low===high) {low-=1;high+=1;}
    const dy=rate?0.2:niceStep((high-low)/5);
    low=Math.floor(low/dy)*dy; high=Math.ceil(high/dy)*dy;
    const x=n=>left+n/xmax*(right-left), y=n=>bottom-(n-low)/(high-low)*(bottom-top);
    const short = n=> n>=1e6? +(n/1e6).toFixed(2)+'M':n>=1000? +(n/1000).toFixed(2)+'k':+n.toPrecision(5);
    const label=(a,b,t,anchor='middle')=>`<text x="${a}" y="${b}" text-anchor="${anchor}">${t}</text>`;
    let svg='';
    for(let i=0;i<=Math.round((high-low)/dy);i++) {
      const n=low+dy*i, v=y(n);
      svg+=`<path d="M${left} ${v}H${right}" stroke="#dfe7e4"/>`+label(left-8,v+4,rate?Math.round(n*100)+'%':+n.toFixed(5),'end');
    }
    for(let i=0;i*dx<=xmax+dx*1e-8;i++) svg+=label(x(i*dx),bottom+18,short(i*dx));
    svg+=label((left+right)/2,h-4,steps?'Environment steps':'Training time (seconds)');
    if(rate && finite(meta.threshold)) {
      const ty=y(meta.threshold);
      svg+=`<path d="M${left} ${ty}H${right}" stroke="#788883" stroke-dasharray="5 4"/>`;
    }
    const order=[...series].sort((a,b)=>Number(a.m===active)-Number(b.m===active));
    for (const {m,points} of order) {
      const path=points.map(p=>`${x(p[xKey])},${y(p[yKey])}`).join(' ');
      const muted=active && m!==active;
      svg+=`<g opacity="${muted ? 0.16 : 1}"><polyline class="trace" points="${path}" fill="none" stroke="${modes[m][1]}" stroke-width="${active===m?3:2.2}" stroke-linejoin="round" stroke-linecap="round"/>`;
      const every=Math.max(1,Math.ceil(points.length/12));
      points.forEach((p,i)=>{if(i%every===0 || i===points.length-1) svg+=`<g transform="translate(${x(p[xKey])} ${y(p[yKey])}) scale(.69) translate(-6 -6)" stroke="white" stroke-width="1.3" fill="${modes[m][1]}">${modes[m][3]}</g>`;});
      svg+='</g>';
    }
    el.innerHTML=`<svg width="100%" height="${h}" role="img" aria-label="Validation ${rate?'success':'return'} by ${steps?'environment steps':'training seconds'}">${svg}<g class="marker"></g></svg><div class="tip" role="status" hidden></div>`;
    const tip=el.querySelector('.tip'), marker=el.querySelector('.marker');
    const coords=[...new Set(all.map(p=>p[xKey]))].sort((a,b)=>a-b);
    let index=-1;
    function inspect(i) {
      index=Math.max(0,Math.min(coords.length-1,i));
      const n=coords[index], px=x(n);
      marker.innerHTML=`<path d="M${px} ${top}V${bottom}" stroke="#56746d" stroke-dasharray="3 3"/>`;
      const axisValue=v=>steps?fmt(v,0)+' steps':dur(v);
      tip.innerHTML=`<small>${axisValue(n)}${steps?'':' · nearest samples'}</small>`;
      for(const {m,points} of series) {
        const p=points.reduce((best,p)=>Math.abs(p[xKey]-n)<Math.abs(best[xKey]-n)?p:best);
        if(steps && p.steps!==n) continue;
        marker.innerHTML+=`<circle cx="${x(p[xKey])}" cy="${y(p[yKey])}" r="4.5" fill="${modes[m][1]}" stroke="white" stroke-width="1.5"/>`;
        tip.innerHTML+=`<div><span>${symbol(m)}${modes[m][0]}</span><b>${rate?pct(p[yKey]):fmt(p[yKey])}</b></div><small>${steps?dur(p.seconds):dur(p.seconds)+' · '+fmt(p.steps,0)+' steps'}</small>`;
      }
      tip.hidden=false;
      tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,px+tip.offsetWidth+12>w?px-tip.offsetWidth-12:px+12))+'px';
      tip.style.top='6px';
    }
    const hide=()=>{marker.innerHTML='';tip.hidden=true;index=-1;};
    el.onpointermove=el.onpointerdown=e=>{
      const px=e.clientX-el.getBoundingClientRect().left;
      const nearest=coords.reduce((i,c,j)=>Math.abs(x(c)-px)<Math.abs(x(coords[i])-px)?j:i,0);
      if(nearest!==index) inspect(nearest);
    };
    el.onpointerleave=e=>{if(e.pointerType!=='touch')hide();}; el.onblur=hide;
    el.onkeydown=e=>{
      if(e.key==='Escape') hide();
      if(['ArrowRight','ArrowLeft','Home','End'].includes(e.key)) {
        e.preventDefault();inspect(e.key==='Home'?0:e.key==='End'?coords.length-1:index+(e.key==='ArrowRight'?1:-1));
      }
    };
  }
  function draw() {
    const seed=$('seed').value;
    const series=ids.map(m=>({m,points:curves(group[m].filter(r=>seed==='all' || r.seed===+seed)).filter(p=>finite(p[axis])&&finite(p[metric]))})).filter(s=>s.points.length);
    for(const b of $('key').children) {b.setAttribute('aria-pressed',focus===b.dataset.mode); b.disabled=!series.some(s=>s.m===b.dataset.mode);}
    for(const [id,value] of [['metric',metric],['axis',axis]]) for(const b of $(id).children) b.setAttribute('aria-pressed',value===b.dataset.value);
    plot($('plot'),series,axis,metric,focus);
    $('caption').textContent=(metric==='success' && finite(meta.threshold) ? `Dashed line: ${pct(meta.threshold)} target. ` : '')+(seed==='all'?'Means across available seeds at each step, including elapsed time. ':`Seed ${seed}. `)+'Select a mode to highlight it. Inspect checkpoints by touch, pointer or arrow keys.';
  }
  draw();
  const observer = new ResizeObserver(entries => requestAnimationFrame(() => {
    for (const {target} of entries) {
      if (!target.isConnected) continue;
      if (target === $('plot')) draw(); else drawRun(target);
    }
  }));
  observer.observe($('plot'));

  const checks=Object.keys(controls).filter(k=>['random','scripted','blind','untrained'].includes(k));
  const testRow=(m,score,control=false)=>{
    const c=control?'#8a9e9c':modes[m][1];
    const label=control?m[0].toUpperCase()+m.slice(1)+' control':symbol(m)+' '+modes[m][0];
    return `<tr class="${m===selected?'featured':''} ${m===checks[0]?'sep':''}"><th scope="row">${label}${m===selected?'<span class="tag">Selected</span>':''}</th><td><span class="rate"><i style="width:${100*(score?.success || 0)}%;background:${c}"></i></span><span class="num">${pct(score?.success)}</span></td><td>${fmt(score?.ret)}</td><td>${fmt(score?.actions)}</td><td>${pct(score?.invalid)}</td></tr>`;
  };
  $('testRows').innerHTML=ids.map(m=>testRow(m,avgScores(m))).join('')+checks.map(m=>testRow(m,controls[m],true)).join('');
  $('mode').innerHTML='<option value="all">All modes</option>'+ids.map(m=>`<option value="${m}">${modes[m][0]}</option>`).join('');
  const sorters={
    mode:(a,b)=>ids.indexOf(a.mode)-ids.indexOf(b.mode) || a.seed-b.seed,
    time:(a,b)=>a.train_s-b.train_s,
    test:(a,b)=>b.test?.success-a.test?.success
  };
  function drawRun(target) {
    const r=runs[+target.dataset.run];
    plot(target,[{m:r.mode,points:r.curve.filter(p=>finite(p.steps)&&finite(p.success))}],'steps','success',null,true);
  }
  function closeRun() {
    const prev=$('runRows').querySelector('.detail');
    if (!prev) return;
    observer.unobserve(prev.querySelector('.plot'));
    prev.previousElementSibling.querySelector('button').setAttribute('aria-expanded','false');
    prev.remove();
  }
  function openRun(b) {
    const already=b.getAttribute('aria-expanded')==='true';
    closeRun(); if(already) return;
    const i=+b.dataset.run,r=runs[i], t=r.test;
    const tr=document.createElement('tr');tr.className='detail';
    tr.innerHTML=`<td colspan="7"><div class="rundetail"><div><h3>${modes[r.mode][0]} · Seed ${r.seed}</h3><p>${modes[r.mode][2]}.</p>${timeFields(r)}<h3>Test metrics</h3><div class="times">${[['Success',pct(t?.success)],['Return',fmt(t?.ret)],['Actions¹',fmt(t?.actions)],['Invalid',pct(t?.invalid)]].map(([label,v])=>`<div><small>${label}</small><strong>${v}</strong></div>`).join('')}</div><p class="hint">¹ Mean actions on successful episodes only.</p><button data-sample="${i}">Export ${r.curve.length} checkpoints · CSV</button></div><div class="mini"><h3>Validation success</h3><p class="hint">Dashed line: ${pct(meta.threshold)} target.</p><div class="plot" tabindex="0" aria-label="Run validation success. Inspect with arrow keys." data-run="${i}"></div></div></div></td>`;
    b.setAttribute('aria-expanded','true'); b.closest('tr').after(tr);
    observer.observe(tr.querySelector('.plot'));
  }
  function drawRows() {
    closeRun();
    const filtered=runs.map((r,i)=>({r,i})).filter(({r})=>$('mode').value==='all'||r.mode===$('mode').value).sort((a,b)=>sorters[$('order').value](a.r,b.r));
    $('count').textContent=`${filtered.length} / ${runs.length}`;
    $('runRows').innerHTML=filtered.map(({r,i})=>`<tr><th scope="row"><button class="inspect" data-run="${i}" aria-expanded="false">${symbol(r.mode)} ${modes[r.mode][0]} / ${r.seed}</button></th><td>${dur(r.train_s)}</td><td>${dur(r.init_s)}</td><td>${fmt(r.test?.ret)}</td><td>${pct(r.test?.success)}</td><td>${fmt(r.rss_mib,1)}</td><td>${r.mode==='workers'?fmt(r.child_mib,1):'–'}</td></tr>`).join('');
    for (const b of $('runRows').querySelectorAll('button')) b.onclick=()=>openRun(b);
  }
  $('mode').onchange=drawRows; $('order').onchange=drawRows; drawRows();

  // CSV data is unrounded, with raw fractional rates and empty cells for missing values.
  const keys=['train_s','init_s','rss_mib','child_mib',...parts.map(([k])=>k)];
  const rows={
    runs:()=>[['mode','seed',...keys,...scoreKeys.map(k=>'test_'+k)],...runs.map(r=>[r.mode,r.seed,...keys.map(k=>r[k]),...scoreKeys.map(k=>r.test?.[k])])],
    validation:(rs=runs)=>[['mode','seed','steps','seconds','success','ret'],...rs.flatMap(r=>r.curve.map(p=>[r.mode,r.seed,p.steps,p.seconds,p.success,p.ret]))],
    test:()=>[['type','policy','seed',...scoreKeys],...runs.map(r=>['run',r.mode,r.seed,...scoreKeys.map(k=>r.test?.[k])]),...checks.map(m=>['control',m,null,...scoreKeys.map(k=>controls[m]?.[k])])]
  };
  const csv=table=>table.map(row=>row.map(v=>v==null?'':typeof v==='string'?'"'+v.replaceAll('"','""')+'"':String(v)).join(',')).join('\r\n')+'\r\n';
  function download(name, text, json=false) {
    const url=URL.createObjectURL(new Blob([text],{type:json?'application/json':'text/csv;charset=utf-8'}));
    const a=document.createElement('a'); a.href=url; a.download=`team9-${name}.${json?'json':'csv'}`;
    document.body.append(a); a.click(); a.remove(); setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  const menu=document.querySelector('.download');
  document.addEventListener('keydown',e=>{if(e.key==='Escape' && menu.open){menu.open=false;menu.querySelector('summary').focus();}});
  document.addEventListener('click',e=>{
    if(!menu.contains(e.target)) menu.open=false;
    const b=e.target.closest('button'); if(!b) return;
    if(b.dataset.file){
      menu.open=false;
      const name=b.dataset.file;
      if(name==='summary') download(name,JSON.stringify(source,null,2),true);
      else download(name,csv(rows[name]()));
    } else if(b.dataset.sample!==undefined){
      const r=runs[+b.dataset.sample];
      download(`${r.mode}-${r.seed}-validation`,csv(rows.validation([r])));
    }
  });
}
