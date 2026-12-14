"""7.4 (check) Gathering replay: a top-down replay of 7.4's groups, to check them by eye.

HOW TO USE: run 7.4_group_behaviors.py first, set SITE, CAMERA and DATE in SETTINGS below (the same as
7.4), then press Run (play button). No Terminal input. No footage is touched.

Reads 7.4's newest <site>_<date>_<camera>_<behavior>_v<n>_group_frames.csv in rule_results/ and the same
frame table 7.4 reads (features or handoff, through 7.4's own loader). Writes one self-contained page,
<...>_group_replay.html, beside it in rule_results/ (git-ignored). Open it in a browser: positions are
numbers only, no images of people. The page loads one web font from Google Fonts and works without it.

What the page shows, on the plan in metres (origin at point A): every placed person as a dot (filled =
stopped or slow, ring = moving), their gaze range (GAZE_NEAR_M..GAZE_FAR_M from 7.4's SETTINGS) as a
thick line, each group as a dashed circle of GROUP_RADIUS_M around its members' mean position, and the
benches (A-B, C-D, F-G, H-I) and reference points. A faint dotted circle marks a moment inside a group's
life when the group was not detected (bridged by 7.4's linking). A side list jumps to each group.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
DATE = "all"            # "all" = every date 7.4 ran on; or one date like "2026-12-02"
BEHAVIOR = "gathering"  # the behavior name in 7.4's output file names
STEP_FRAMES = 4         # draw every Nth processed frame (4 = about 2.4 per second; the page stays ~10 MB)
RECORDINGS = "all"      # "all", or a list of recording numbers to keep, e.g. ["01"] (clip_id ..._<NN><cc>)
# ===========================================================================

spec = importlib.util.spec_from_file_location("group_behaviors_74", HERE / "7.4_group_behaviors.py")
g74 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g74)


def newest_group_frames(out_dir, tag):
    pat = re.compile(rf"^{re.escape(tag)}_{re.escape(BEHAVIOR)}_v(\d+)_group_frames\.csv$")
    found = sorted((int(m.group(1)), p) for p in out_dir.glob("*.csv") if (m := pat.match(p.name)))
    if not found:
        raise SystemExit(f"No {tag}_{BEHAVIOR}_v<n>_group_frames.csv in {out_dir}: run 7.4_group_behaviors.py first")
    return found[-1][1]


def plan_reference(cfg):
    cam = ROOT / "Data" / "Sites" / SITE / CAMERA
    calib = json.load(open(cam / "calibration_master.json"))
    points = {k: [round(v["ground_xy_m"][0], 2), round(v["ground_xy_m"][1], 2)] for k, v in calib.get("points", {}).items()}
    area = json.load(open(cam / "study_area_ground.geojson"))
    poly = [[round(x, 2), round(y, 2)] for x, y in area["features"][0]["geometry"]["coordinates"][0]]
    camera = [round(v, 2) for v in calib.get("camera_xyz_m", [0, 0])[:2]]
    return points, poly, camera


def build(cfg, date, source):
    frames, fps, _ = g74.load_frames(cfg, date, source)
    out_dir = cfg["site_dir"] / "rule_results"
    gpath = newest_group_frames(out_dir, g74.da.day_tag(cfg, date))
    gf = pd.read_csv(gpath).drop_duplicates(["frame", "group_id", "person_id"])
    frames["recording"] = frames["clip_id"].str.extract(r"_(\d{2})[a-z]{2}$", expand=False).fillna("00")
    if RECORDINGS != "all":
        frames = frames[frames["recording"].isin(RECORDINGS)]
    d = frames[frames["position_x"].notna() & (frames["uncertainty_m"] <= g74.MAX_UNCERTAINTY_M)]
    days = np.sort(d["day_frame"].unique())
    shown = days[::STEP_FRAMES]
    d = d[d["day_frame"].isin(shown)]
    gf = gf[gf["frame"].isin(set(days))]
    gids = sorted(gf["group_id"].unique())
    gi = {g: i for i, g in enumerate(gids)}
    member = {(f, p): gi[g] for f, p, g in zip(gf["frame"], gf["person_id"], gf["group_id"])}
    pids = sorted(d["person_id"].unique())
    pidx = {p: i for i, p in enumerate(pids)}
    pos = (d[["day_frame", "person_id", "position_x", "position_y"]].drop_duplicates(["day_frame", "person_id"])
           .rename(columns={"day_frame": "frame"}))
    # the group's centre at each shown frame where it was detected (mean position of its members)
    cen = (gf[gf["frame"].isin(set(shown))].merge(pos, on=["frame", "person_id"], how="inner")
           .groupby(["group_id", "frame"])[["position_x", "position_y"]].mean().round(2))
    # groups: summary and, for each shown frame inside a group's life, its centre (or the last one, faint)
    gsum, centres = [], {}
    for g, x in gf.groupby("group_id"):
        i = gi[g]
        fr = np.sort(x["frame"].unique())
        sizes = x.groupby("frame").size()
        gsum.append({"group_id": g.split("_")[-1], "start": g74.da.clock(fr[0] / fps)[:8], "end": g74.da.clock(fr[-1] / fps)[:8],
                     "duration_s": round((fr[-1] - fr[0]) / fps, 1), "size_median": int(sizes.median()), "size_max": int(sizes.max()),
                     "confidence": round(float(x["confidence"].mean()), 2) if "confidence" in x else None})
        here = cen.loc[g] if g in cen.index.get_level_values(0) else pd.DataFrame(columns=["position_x", "position_y"])
        last = None
        for f in shown[(shown >= fr[0]) & (shown <= fr[-1])]:
            if f in here.index:
                last = here.loc[f].tolist()
                centres.setdefault(int(f), []).append([i, last[0], last[1], 0])
            elif last is not None:
                centres.setdefault(int(f), []).append([i, last[0], last[1], 1])
    frames_out = []
    stopped_speed = g74.SLOW_SPEED_MS
    for f, x in d.groupby("day_frame", sort=True):
        ppl = []
        for r in x.itertuples(index=False):
            fx = None if pd.isna(r.facing_x) else round(float(r.facing_x), 2)
            fy = None if pd.isna(r.facing_y) else round(float(r.facing_y), 2)
            st = int(bool(r.in_stop) or (not pd.isna(r.speed) and r.speed < stopped_speed))
            ppl.append([pidx[r.person_id], round(float(r.position_x), 2), round(float(r.position_y), 2), fx, fy, st,
                        member.get((f, r.person_id), -1)])
        frames_out.append([round(float(x["clock_s"].iloc[0]), 2), ppl, centres.get(int(f), [])])
    points, poly, camera = plan_reference(cfg)
    data = {"frames": frames_out, "pids": [p.split("_")[-1] for p in pids], "points": points, "poly": poly, "camera": camera,
            "R": g74.GROUP_RADIUS_M, "near": g74.GAZE_NEAR_M, "far": g74.GAZE_FAR_M, "groups": sorted(gsum, key=lambda r: r["start"]),
            "gids": [g.split("_")[-1] for g in gids], "title": f"{SITE} {CAMERA} {date}", "source": gpath.name}
    html = PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out = out_dir / gpath.name.replace("_group_frames.csv", "_group_replay.html")
    out.write_text(html, encoding="utf-8")
    print(f"{gpath.name}: {len(gids)} groups, {len(frames_out)} frames shown (every {STEP_FRAMES}th)\nWrote {out}")


def main():
    cfg = load_config(SITE, CAMERA)
    source = g74.pick_source(cfg)
    for date in g74.dates_for(cfg, source):
        build(cfg, date, source)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gathering replay</title>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#0a2540;--panel:#0f2e4f;--line:#1f4670;--ink:#fff;--mute:#a9c3dc;--sky:#8fd3ff;--pink:#ff5c8a}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Hanken Grotesk",system-ui,sans-serif}
button,select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:8px;min-height:40px;padding:0 12px;cursor:pointer}
header{max-width:1240px;margin:0 auto;padding:18px 16px 6px}h1{font-weight:300;font-size:clamp(26px,4vw,40px);line-height:1.05;margin:0 0 6px}
header p{margin:0;color:var(--mute);max-width:80ch;font-size:14px}
main{max-width:1240px;margin:0 auto;padding:8px 16px 24px;display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px}
@media(max-width:860px){main{grid-template-columns:minmax(0,1fr)}}
.stage{background:#081d33;border:1px solid var(--line);border-radius:12px;overflow:hidden}canvas{display:block;width:100%;height:auto}
.ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px;border-top:1px solid var(--line)}
.ctl input[type=range]{flex:1 1 240px;accent-color:var(--pink)}.time{font-variant-numeric:tabular-nums;font-size:20px;font-weight:600}
.tg{display:flex;flex-wrap:wrap;gap:14px;padding:0 10px 12px;color:var(--mute);font-size:14px}.stat{color:var(--mute);font-size:13px;padding:0 10px 10px}
aside{background:var(--panel);border:1px solid var(--line);border-radius:12px;display:flex;flex-direction:column;max-height:900px}
aside h2{font-size:17px;margin:0;padding:12px 14px 6px}#list{overflow:auto;padding:0 8px 8px}
.g{display:grid;grid-template-columns:12px 52px minmax(0,1fr) auto;gap:8px;align-items:center;width:100%;text-align:left;border:1px solid transparent;background:none;padding:6px 8px}
.g:hover,.g.on{background:#163a61}.g.on{border-color:var(--pink)}.g i{width:12px;height:12px;border-radius:50%}.g small,.g em{color:var(--mute);font-size:12px;font-style:normal}
</style></head><body>
<header><h1 id="ttl">Gathering replay</h1><p>Dots: people (filled = stopped or slow, ring = moving). Thick line: gaze range. Dashed circle: a group (radius around its members' mean position). Faint dotted circle: inside a group's life but not detected at that moment. Space = play; arrows = 5 s (shift: 60 s).</p></header>
<main><section><div class="stage"><canvas id="cv"></canvas>
<div class="ctl"><button id="play">&#9654;</button><span class="time" id="time"></span><input id="slider" type="range" min="0" value="0">
<select id="speed"><option>5</option><option selected>10</option><option>30</option><option>60</option><option>120</option></select><span style="color:var(--mute)">&times;</span></div>
<div class="tg"><label><input type="checkbox" id="tF" checked> gaze range</label><label><input type="checkbox" id="tC" checked> group circles</label><label><input type="checkbox" id="tI"> person ids</label></div>
<div class="stat" id="stat"></div></div></section>
<aside><h2 id="gh"></h2><div id="list"></div></aside></main>
<script id="data" type="application/json">__DATA__</script>
<script>
{
const D=JSON.parse(document.getElementById('data').textContent),F=D.frames,T=F.map(f=>f[0]);
const cv=document.getElementById('cv'),cx=cv.getContext('2d'),$=id=>document.getElementById(id);
const PAL=['#ff5c8a','#ffb340','#7ee081','#c08bff','#ffe066','#4fd1c5','#ff8a5c','#f78fd6','#8fd3ff','#b8f28a'];
const X0=-9,X1=16,Y0=-5,Y1=21;let idx=0,sel=-1,playing=false,last=0,clock=T[0];
$('ttl').textContent='Gathering replay, '+D.title;$('gh').textContent=D.groups.length+' groups';$('slider').max=F.length-1;
const px=x=>(x-X0)/(X1-X0)*cv._w,py=y=>(Y1-y)/(Y1-Y0)*cv._h,sc=()=>cv._w/(X1-X0);
const hms=s=>{const h=Math.floor(s/3600),m=Math.floor(s%3600/60),c=(s%60).toFixed(1);return `${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${c.padStart(4,'0')}`};
function sz(){const w=cv.clientWidth,r=devicePixelRatio||1,h=w*(Y1-Y0)/(X1-X0);cv.width=w*r;cv.height=h*r;cx.setTransform(r,0,0,r,0,0);cv._w=w;cv._h=h;draw()}
function base(){cx.fillStyle='#081d33';cx.fillRect(0,0,cv._w,cv._h);cx.strokeStyle='#143656';cx.lineWidth=1;cx.fillStyle='#4f7396';cx.font='11px sans-serif';
 for(let x=-5;x<=X1;x+=5){cx.beginPath();cx.moveTo(px(x),0);cx.lineTo(px(x),cv._h);cx.stroke();cx.fillText(x+' m',px(x)+3,cv._h-5)}
 for(let y=-5;y<=Y1;y+=5){cx.beginPath();cx.moveTo(0,py(y));cx.lineTo(cv._w,py(y));cx.stroke();cx.fillText(y+' m',3,py(y)-3)}
 cx.beginPath();D.poly.forEach(([x,y],i)=>i?cx.lineTo(px(x),py(y)):cx.moveTo(px(x),py(y)));cx.closePath();cx.fillStyle='rgba(143,211,255,.06)';cx.fill();cx.strokeStyle='rgba(143,211,255,.55)';cx.lineWidth=1.5;cx.stroke();
 const P=D.points;cx.strokeStyle='#e7d9b0';cx.lineWidth=5;cx.lineCap='round';[['A','B'],['C','D'],['F','G'],['H','I']].forEach(([a,b])=>{if(P[a]&&P[b]){cx.beginPath();cx.moveTo(px(P[a][0]),py(P[a][1]));cx.lineTo(px(P[b][0]),py(P[b][1]));cx.stroke()}});
 cx.fillStyle='#e7d9b0';cx.font='600 12px sans-serif';Object.entries(P).forEach(([k,[x,y]])=>{cx.beginPath();cx.arc(px(x),py(y),2.5,0,7);cx.fill();cx.fillText(k,px(x)+4,py(y)-4)});
 const [a,b]=D.camera;cx.fillStyle='#8fd3ff';cx.beginPath();cx.moveTo(px(a),py(b)-8);cx.lineTo(px(a)-7,py(b)+6);cx.lineTo(px(a)+7,py(b)+6);cx.closePath();cx.fill()}
function circle(g,x,y,faint){const s=sc(),col=PAL[g%PAL.length];cx.globalAlpha=(sel>=0&&g!==sel?.15:1)*(faint?.5:1);cx.setLineDash(faint?[2,6]:[6,5]);cx.strokeStyle=col;cx.lineWidth=2;
 cx.beginPath();cx.arc(px(x),py(y),D.R*s,0,7);cx.stroke();cx.setLineDash([]);cx.fillStyle=col;cx.font='700 13px sans-serif';cx.fillText(D.gids[g],px(x)+D.R*s*.72,py(y)-D.R*s*.72);cx.globalAlpha=1}
function draw(){base();const fr=F[idx],s=sc();let n=0;const live=new Set();
 if($('tC').checked)fr[2].forEach(([g,x,y,h])=>{circle(g,x,y,h);if(!h)live.add(g)});
 fr[1].forEach(([pi,x,y,fx,fy,st,g])=>{n++;const col=g>=0?PAL[g%PAL.length]:'#cfe3f5',X=px(x),Y=py(y);cx.globalAlpha=sel>=0&&g!==sel?.25:1;
  if($('tF').checked&&fx!==null){cx.strokeStyle=col;cx.lineWidth=3.5;cx.globalAlpha*=.55;cx.beginPath();cx.moveTo(X+fx*D.near*s,Y-fy*D.near*s);cx.lineTo(X+fx*D.far*s,Y-fy*D.far*s);cx.stroke();cx.globalAlpha/=.55}
  cx.beginPath();cx.arc(X,Y,g>=0?5.5:4,0,7);if(st){cx.fillStyle=col;cx.fill()}else{cx.strokeStyle=col;cx.lineWidth=2;cx.stroke()}
  if($('tI').checked){cx.fillStyle='#cfe3f5';cx.font='10px sans-serif';cx.fillText(D.pids[pi],X+6,Y+12)}cx.globalAlpha=1});
 $('time').textContent=hms(T[idx]);$('slider').value=idx;$('stat').textContent=`${n} people placed, ${live.size} groups detected at this moment · source: ${D.source}`}
function seek(t){let lo=0,hi=T.length-1;while(lo<hi){const m=(lo+hi)>>1;T[m]<t?lo=m+1:hi=m}idx=lo;clock=T[idx];draw()}
function loop(ts){if(!playing)return;const dt=last?(ts-last)/1000:0;last=ts;clock+=dt*(+$('speed').value);if(idx<T.length-1&&clock>T[idx+1]&&T[idx+1]-T[idx]>60)clock=T[idx+1];
 if(clock>=T[T.length-1]){playing=false;$('play').innerHTML='&#9654;'}seek(clock);if(playing)requestAnimationFrame(loop)}
function toggle(){playing=!playing;$('play').innerHTML=playing?'&#10074;&#10074;':'&#9654;';if(playing){last=0;clock=T[idx];requestAnimationFrame(loop)}}
$('play').onclick=toggle;$('slider').oninput=e=>{idx=+e.target.value;draw()};['tF','tC','tI'].forEach(k=>$(k).onchange=draw);
addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.code==='Space'){e.preventDefault();toggle()}if(e.key==='ArrowRight')seek(T[idx]+(e.shiftKey?60:5));if(e.key==='ArrowLeft')seek(T[idx]-(e.shiftKey?60:5))});
const toS=c=>{const[h,m,s]=c.split(':').map(Number);return h*3600+m*60+s},esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
$('list').innerHTML=D.groups.map(g=>{const i=D.gids.indexOf(g.group_id),d=g.duration_s>=120?(g.duration_s/60).toFixed(1)+' min':Math.round(g.duration_s)+' s';
 return `<button class="g" data-i="${i}"><i style="background:${PAL[i%PAL.length]}"></i><b>${esc(g.group_id)}</b><small>${esc(g.start)} · ${g.size_median} (max ${g.size_max}) · conf ${g.confidence}</small><em>${d}</em></button>`}).join('');
document.querySelectorAll('.g').forEach(b=>b.onclick=()=>{const i=+b.dataset.i;sel=sel===i?-1:i;document.querySelectorAll('.g').forEach(x=>x.classList.toggle('on',+x.dataset.i===sel));
 if(sel>=0)seek(toS(D.groups.find(g=>g.group_id===D.gids[i]).start));else draw()});
new ResizeObserver(sz).observe(cv);sz();
}
</script></body></html>"""

if __name__ == "__main__":
    main()
