import fs from 'node:fs';
const text=fs.readFileSync('report/disclosure.tex','utf8').trim();
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const lines=[''];for(const w of text.split(/\s+/)){const row=lines.at(-1);if(row.length+w.length+1>86)lines.push(w);else lines[lines.length-1]=(row+' '+w).trim()}
const h=90+lines.length*25;
const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="940" height="${h}" viewBox="0 0 940 ${h}" role="img"><title>AI use disclosure</title><desc>${esc(text)}</desc><rect width="940" height="${h}" fill="#fff1f1" rx="8"/><path fill="#b4232d" d="M0 0h7v${h}H0z"/><g fill="#a61725" font-family="Arial, sans-serif"><text x="28" y="38" font-size="19" font-weight="bold">AI USE DISCLOSURE</text>${lines.map((l,i)=>`<text x="28" y="${74+i*25}" font-size="18">${esc(l)}</text>`).join('')}</g></svg>`;
fs.writeFileSync('results/figures/ai-disclosure.svg',svg);
const note=`<aside id="ai-use" style="background:#fff1f1;color:#a61725;border-left:5px solid #b4232d;padding:18px 22px;margin:26px auto 38px;max-width:1180px;font:15px/1.55 system-ui,sans-serif;border-radius:4px"><strong style="color:#a61725;display:block;margin-bottom:6px;letter-spacing:.045em">AI USE DISCLOSURE</strong>${esc(text)}</aside>`;
for(const dir of ['docs','results/dashboard','results/replication/dashboard'])for(const file of fs.readdirSync(dir).filter(x=>x.endsWith('.html'))){const path=dir+'/'+file;let s=fs.readFileSync(path,'utf8');if(s.includes('id="ai-use"'))continue;if(s.includes('</main>'))s=s.replace('</main>',note+'</main>').replace('<nav>',`<nav><a href="#ai-use" style="color:#ac202b;font-weight:650">AI disclosure</a>`);else s+=note;fs.writeFileSync(path,s)}
