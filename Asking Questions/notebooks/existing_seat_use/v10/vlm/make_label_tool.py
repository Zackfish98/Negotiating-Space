"""Write samples/label_tool.html: a local page (open the file in a browser, nothing is uploaded) that shows each
sample's frame and crop with one dropdown per field (labels.json) and exports hand_labels.csv.
The page does NOT show the model's answers or the pipeline's state, so the hand check stays blind."""
import json
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; S = H / 'samples'
M = pd.read_csv(S / 'manifest.csv'); LAB = json.loads((H / 'labels.json').read_text())
sids = M.sid.tolist()
html = """<!doctype html><html><head><meta charset="utf-8"><title>Hand labels — bench-left1</title>
<style>
body{font:14px -apple-system,system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:12px;align-items:center;z-index:2}
header b{font-size:15px} .bar{flex:1;height:6px;background:#eee;border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:#2e7d5b}
button{font:inherit;padding:6px 12px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}button.primary{background:#2e7d5b;color:#fff;border-color:#2e7d5b}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:16px;padding:16px;max-width:1500px;margin:auto}
.imgs{display:grid;grid-template-columns:2fr 1fr;gap:10px}.imgs img{width:100%;border-radius:6px;background:#ddd}
.panel{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px}
label{display:block;font-weight:600;margin:12px 0 4px} select,textarea{width:100%;font:inherit;padding:6px;border:1px solid #bbb;border-radius:6px}
.def{color:#666;font-size:12px;margin-top:3px;min-height:16px}.nav{display:flex;gap:8px;margin-top:14px}.done{color:#2e7d5b;font-weight:600}
.hint{color:#666;font-size:12px;margin-top:10px;line-height:1.5}
</style></head><body>
<header><b id="title"></b><span id="count"></span><div class="bar"><i id="prog"></i></div>
<button onclick="exportCsv()" class="primary">Export hand_labels.csv</button></header>
<main><div><div class="imgs"><img id="frame"><img id="crop"></div>
<p class="hint">Label only the person in the <b style="color:#c00">red box</b>. Grey boxes are other people. Judge this single moment.</p></div>
<div class="panel"><div id="fields"></div><label>Note</label><textarea id="note" rows="2"></textarea>
<div class="nav"><button onclick="go(-1)">← Prev</button><button onclick="go(1)" class="primary">Save &amp; next →</button><button onclick="jump()">Next unlabelled</button></div>
<p class="hint">Keys: ← / → to move. Progress is kept in this browser. Export when done (or any time) and put the file in <code>vlm/samples/hand_labels.csv</code>.</p></div></main>
<script>
const SIDS=__SIDS__, LAB=__LAB__, FIELDS=Object.keys(LAB), KEY='bench_left1_hand_labels_v1';
let store={}; try{store=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
let i=0;
const f=document.getElementById('fields');
FIELDS.forEach(k=>{f.insertAdjacentHTML('beforeend',`<label>${k.replace(/_/g,' ')}</label><select id="${k}"><option value="">—</option>${Object.keys(LAB[k]).map(o=>`<option>${o}</option>`).join('')}</select><div class="def" id="${k}_def"></div>`);
 document.getElementById(k).onchange=e=>{document.getElementById(k+'_def').textContent=LAB[k][e.target.value]||''}});
function save(){const s=SIDS[i],r={};FIELDS.forEach(k=>r[k]=document.getElementById(k).value);r.note=document.getElementById('note').value;store[s]=r;try{localStorage.setItem(KEY,JSON.stringify(store))}catch(e){}}
function full(r){return r&&FIELDS.every(k=>r[k])}
function show(){const s=SIDS[i],r=store[s]||{};document.getElementById('frame').src=s+'_frame.jpg';document.getElementById('crop').src=s+'_crop.jpg';
 FIELDS.forEach(k=>{const el=document.getElementById(k);el.value=r[k]||'';document.getElementById(k+'_def').textContent=LAB[k][el.value]||''});
 document.getElementById('note').value=r.note||'';const n=SIDS.filter(x=>full(store[x])).length;
 document.getElementById('title').innerHTML=s+(full(r)?' <span class="done">✓</span>':'');document.getElementById('count').textContent=`${i+1} / ${SIDS.length} · labelled ${n}`;
 document.getElementById('prog').style.width=(100*n/SIDS.length)+'%'}
function go(d){save();i=Math.max(0,Math.min(SIDS.length-1,i+d));show()}
function jump(){save();const k=SIDS.findIndex(x=>!full(store[x]));if(k>=0){i=k;show()}}
document.addEventListener('keydown',e=>{if(e.target.tagName==='TEXTAREA')return;if(e.key==='ArrowRight')go(1);if(e.key==='ArrowLeft')go(-1)});
function exportCsv(){save();const q=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const rows=[['sid',...FIELDS.map(k=>'hand_'+k),'hand_note'].join(',')];SIDS.forEach(s=>{const r=store[s];if(r&&FIELDS.some(k=>r[k]))rows.push([s,...FIELDS.map(k=>r[k]),r.note].map(q).join(','))});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{type:'text/csv'}));a.download='hand_labels.csv';a.click()}
show();
</script></body></html>"""
(S / 'label_tool.html').write_text(html.replace('__SIDS__', json.dumps(sids)).replace('__LAB__', json.dumps(LAB)))
print('wrote', S / 'label_tool.html')
