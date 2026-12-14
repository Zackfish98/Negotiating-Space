"""All non-testing ESP32 videos: resumable processing, unchanged shared feature/rule code.
No clip selection, no reuse of v8 pilot inference, no source modification.
10 Hz target / native-size YOLOv8m-pose / conf .20 follow repository detection settings.
Uncalibrated image association is explicit; metric ground tracking cannot run without calibration.
"""
import os
os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/esp32-yolo-config')
import argparse,json,hashlib,subprocess,sys,time,traceback,warnings
from pathlib import Path
import importlib.util
import cv2,numpy as np,pandas as pd,torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--videos',required=True);p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
ROOT=Path(a.repo).resolve();VIDEOS=Path(a.videos).resolve();OUT=Path(a.out).resolve();OUT.mkdir(parents=True,exist_ok=True)
for sub in ['','Detection/features','Detection/processing','Naming_Behaviors']:sys.path.insert(0,str(ROOT/sub))
import feature_registry as fr
import tracking_utils as tu
spec=importlib.util.spec_from_file_location('apply_rules',ROOT/'Naming_Behaviors/7.1_apply_rules.py');ar=importlib.util.module_from_spec(spec);spec.loader.exec_module(ar)
model=YOLO(a.model);device=tu.pick_device();target_fps=10.
files=sorted(x for x in VIDEOS.rglob('*') if x.is_file() and x.suffix.lower() in ['.mp4','.mov','.avi','.mkv','.m4v'] and 'testing' not in x.relative_to(VIDEOS).parts)
excluded=sorted(str(x.relative_to(VIDEOS)) for x in VIDEOS.rglob('*') if x.is_file() and x.suffix.lower() in ['.mp4','.mov','.avi','.mkv','.m4v'] and 'testing' in x.relative_to(VIDEOS).parts)
manifest=[dict(relative_path=str(x.relative_to(VIDEOS)),clip_id='__'.join(x.relative_to(VIDEOS).with_suffix('').parts),folder=x.parent.name,bytes=x.stat().st_size,mtime_ns=x.stat().st_mtime_ns) for x in files]
(OUT/'inventory.json').write_text(json.dumps(dict(included=manifest,excluded_testing=excluded),indent=2))
settings=dict(repo=str(ROOT),videos=str(VIDEOS),model=str(Path(a.model).resolve()),model_sha256=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),target_fps=target_fps,imgsz='native longest side rounded to 32 (shared imgsz_for)',confidence=.20,inference_batch_size=8,device=device,clip_identity='reset per clip; no continuity assumed',association='image IoU Hungarian >= .25 maximum gap 1 encoded second; not ground tracker',calibration=None,wall_clock_verified=False,rules='unchanged Sitting v3 / Standing v2',included_videos=len(files),excluded_testing=len(excluded),source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['Detection/features/feature_registry.py','Naming_Behaviors/7.1_apply_rules.py','Naming_Behaviors/rule_engine.py','Behaviors/Sitting/rules.json','Behaviors/Standing/rules.json']})
(OUT/'settings.json').write_text(json.dumps(settings,indent=2))
(OUT/'clips').mkdir(exist_ok=True)
start=time.time()
def refresh():
 statuses=[]
 for item in manifest:
  sp=OUT/'clips'/item['clip_id']/'status.json'; row=dict(item)
  row.update(json.loads(sp.read_text()) if sp.exists() else dict(status='pending'))
  statuses.append(row)
 pd.DataFrame(statuses).to_csv(OUT/'processing_ledger.csv',index=False)
 pd.DataFrame(statuses).groupby(['folder','status']).size().rename('videos').reset_index().to_csv(OUT/'processing_progress.csv',index=False)
refresh()
for ix,(src,item) in enumerate(zip(files,manifest),1):
 clip=item['clip_id'];d=OUT/'clips'/clip;d.mkdir(exist_ok=True);sp=d/'status.json'
 if sp.exists() and json.loads(sp.read_text()).get('status') in ['complete','complete_with_decode_gaps']:continue
 stamp=dict(status='running',started_utc=pd.Timestamp.now(tz='UTC').isoformat());sp.write_text(json.dumps(stamp));refresh()
 try:
  meta=json.loads(subprocess.check_output(['/opt/homebrew/bin/ffprobe','-v','error','-show_streams','-show_format','-of','json',str(src)]));(d/'metadata.json').write_text(json.dumps(meta,indent=2));stream=next(s for s in meta['streams'] if s['codec_type']=='video')
  duration=float(meta['format']['duration']);cap=cv2.VideoCapture(str(src));native=float(cap.get(cv2.CAP_PROP_FPS));stride=max(1,round(native/target_fps));process_fps=native/stride
  if not cap.isOpened() or not native>0:raise RuntimeError('Cannot open video or invalid source FPS')
  rows=[];frames=[];active={};nextid=0;idx=0;decoded=0;sample=0;clip_start=time.time();sizes=set()
  # Sequential decoding and batched inference preserve all scheduled samples.
  def samples():
   source_index=0; batch=[];indices=[]
   while True:
    ok,image=cap.read()
    if not ok:break
    if source_index%stride==0:batch.append(image);indices.append(source_index)
    source_index+=1
    if len(batch)==8:
     result=model.predict(batch,imgsz=tu.imgsz_for(batch[0].shape,None),conf=.20,device=device,verbose=False)
     for si,im,res in zip(indices,batch,result):yield si,im,res
     batch=[];indices=[]
   if batch:
    result=model.predict(batch,imgsz=tu.imgsz_for(batch[0].shape,None),conf=.20,device=device,verbose=False)
    for si,im,res in zip(indices,batch,result):yield si,im,res
   yield source_index,None,None
  for idx,img,res in samples():
   if img is None:decoded=idx;break
   t=idx/native;sizes.add((img.shape[1],img.shape[0]))
   boxes=res.boxes.xyxy.cpu().numpy();conf=res.boxes.conf.cpu().numpy();kp=res.keypoints.data.cpu().numpy()
   old=[i for i in active if t-active[i][1]<=1.0];assigned={}
   if old and len(boxes):
    overlaps=tu.iou_matrix(np.array([active[i][0] for i in old]),boxes);ii,jj=linear_sum_assignment(1-overlaps)
    assigned={int(j):old[i] for i,j in zip(ii,jj) if overlaps[i,j]>=.25}
   for j,b in enumerate(boxes):
    tid=assigned.get(j)
    if tid is None:nextid+=1;tid=nextid
    active[tid]=(b,t)
    row=dict(track_id=tid,frame=sample,source_frame=idx,source_media_s=t,position_x=np.nan,position_y=np.nan,confidence=float(conf[j]),x1=b[0],y1=b[1],x2=b[2],y2=b[3])
    for k,(x,y,c) in enumerate(kp[j]):
     for suffix,val in zip(['x','y','c'],[x,y,c]):row[f'kp{k}_{suffix}']=float(val)
    rows.append(row)
   frames.append(dict(sample=sample,source_frame=idx,media_s=t,detected_people=len(boxes)))
   sample+=1;idx+=1
  cap.release()
  if not decoded:raise RuntimeError('No decoded frames')
  pd.DataFrame(frames).to_csv(d/'frame_counts.csv',index=False)
  raw=pd.DataFrame(rows);raw.to_csv(d/'detections.csv.gz',index=False)
  features=pd.concat([fr.measure_frames(g,process_fps,cam=None) for _,g in raw.groupby('track_id')],ignore_index=True) if len(raw) else pd.DataFrame()
  ep_counts={};win_counts={}
  if len(features):
   f=features
   f['pose_candidate']=np.select([f.hip_angle.between(30,125),f.hip_angle.ge(130)],['sitting_pose','upright_pose'],default='unknown_pose')
   f['pose_unknown_reason']=np.where(f.hip_angle.isna(),'insufficient_confident_joints',np.where(f.pose_candidate.eq('unknown_pose'),'angle_outside_ranges',''))
   f['partial_pose']=f[[f'kp{k}_c' for k in range(5,17)]].lt(.5).any(axis=1)
   f['final_state']='unknown';f['final_unknown_reason']='missing_calibration_metric_displacement_and_movement'
   f['left_time_censored']=f.groupby('track_id').t_s.transform('min').le(1/process_fps)
   f['right_time_censored']=f.groupby('track_id').t_s.transform('max').ge((decoded-1)/native-1/process_fps)
   f.to_csv(d/'features_frames.csv.gz',index=False)
   tracks=pd.DataFrame({'track_id':f.track_id.unique()})
   for behavior in ['Sitting','Standing']:
    rule=json.loads((ROOT/'Behaviors'/behavior/'rules.json').read_text());w,e=ar.windowed_rule(rule,f,tracks,ar.parse_expressions(rule),process_fps)
    for tab,label in [(w,'windows'),(e,'episodes')]:tab.to_csv(d/f'{behavior}_{label}.csv',index=False)
    ep_counts[behavior]=len(e);win_counts[behavior]=len(w)
   pose=f.pose_candidate.value_counts().to_dict();partial=float(f.partial_pose.mean())
  else:pose={};partial=None
  expected=int(stream.get('nb_frames') or decoded);gaps=max(0,expected-decoded)
  result=dict(status='complete_with_decode_gaps' if gaps else 'complete',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),encoded_duration_s=duration,source_fps=native,stride=stride,process_fps=process_fps,decoded_frames=decoded,expected_frames=expected,decode_gap_frames=gaps,sampled_frames=sample,person_samples=len(rows),tracklets=nextid,display_sizes=sorted(sizes),pose_counts=pose,partial_pose_fraction=partial,rule_windows=win_counts,rule_episodes=ep_counts,processing_seconds=round(time.time()-clip_start,2),metric_stages='blocked_missing_ESP32_calibration',wall_clock_verified=False)
  sp.write_text(json.dumps(result,indent=2));print(f'{ix}/{len(files)} {clip} '+json.dumps(result),flush=True)
 except Exception as ex:
  sp.write_text(json.dumps(dict(status='failed',error=str(ex),traceback=traceback.format_exc()),indent=2));print(f'FAILED {clip} {ex}',flush=True)
 refresh()
(OUT/'batch_finished.json').write_text(json.dumps(dict(finished_utc=pd.Timestamp.now(tz='UTC').isoformat(),elapsed_s=time.time()-start),indent=2))
print('BATCH FINISHED',flush=True)
