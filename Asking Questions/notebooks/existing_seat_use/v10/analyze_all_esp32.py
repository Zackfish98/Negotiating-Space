"""Furniture candidates and research evidence for EVERY non-testing video.
Object boxes are candidates, not verified physical-seat inventory or occupancy truth.
"""
import os
os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/esp32-yolo-config')
import argparse,json,sys,hashlib
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
p=argparse.ArgumentParser()
for key in ['repo','run','model']:p.add_argument('--'+key,required=True)
a=p.parse_args();ROOT=Path(a.repo).resolve();RUN=Path(a.run).resolve()
sys.path.insert(0,str(ROOT/'Detection/processing'));import tracking_utils as tu
ledger=pd.read_csv(RUN/'processing_ledger.csv');assert len(ledger)==267
ledger=ledger[ledger.status.isin(['complete','complete_with_decode_gaps'])].copy()
settings=json.loads((RUN/'settings.json').read_text());VIDEOS=Path(settings['videos']);out=RUN/'research';out.mkdir(exist_ok=True)
model=YOLO(a.model);device=tu.pick_device();wanted=[k for k,v in model.names.items() if v in ['bench','chair','dining table']];summary=[];status=[]
for ix,item in enumerate(ledger.itertuples(),1):
 d=RUN/'clips'/item.clip_id;dest=d/'research';dest.mkdir(exist_ok=True);done=dest/'complete.json'
 if done.exists():summary.append(json.loads(done.read_text()));continue
 try:
  source=VIDEOS/item.relative_path;cap=cv2.VideoCapture(str(source));duration=float(item.encoded_duration_s);objects=[]
  for t in np.arange(0,duration,1.):
   cap.set(cv2.CAP_PROP_POS_MSEC,float(t*1000));ok,img=cap.read()
   if not ok:continue
   r=model.predict(img,classes=wanted,imgsz=tu.imgsz_for(img.shape,None),conf=.25,device=device,verbose=False)[0]
   for box,cls,conf in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy()):
    objects.append(dict(media_s=float(t),object_class=model.names[int(cls)],confidence=float(conf),x1=box[0],y1=box[1],x2=box[2],y2=box[3]))
  cap.release();O=pd.DataFrame(objects,columns=['media_s','object_class','confidence','x1','y1','x2','y2']);O.to_csv(dest/'furniture_candidates.csv',index=False)
  counts=pd.read_csv(d/'frame_counts.csv');fpath=d/'features_frames.csv.gz';F=pd.read_csv(fpath) if fpath.exists() else pd.DataFrame()
  # All scheduled frames, including zero-person frames, stay in the denominator.
  pose=F.groupby(['frame','pose_candidate']).size().unstack(fill_value=0) if len(F) else pd.DataFrame()
  pc=counts.merge(pose,left_on='sample',right_index=True,how='left')
  for c in ['sitting_pose','upright_pose','unknown_pose']:
   if c not in pc:pc[c]=0
   pc[c]=pc[c].fillna(0)
  pc.to_csv(dest/'pose_counts_by_frame.csv',index=False)
  hits=[]
  for ob in O.itertuples():
   if ob.object_class not in ['bench','chair'] or not len(F):continue
   selected=F[(F.t_s-ob.media_s).abs()<=.5/float(item.process_fps)+1e-4].copy()
   valid=selected.kp11_c.ge(.5)&selected.kp12_c.ge(.5)
   hx=(selected.kp11_x+selected.kp12_x)/2;hy=(selected.kp11_y+selected.kp12_y)/2
   overlap=valid&hx.between(ob.x1,ob.x2)&hy.between(ob.y1,ob.y2)
   hits.append(dict(media_s=ob.media_s,object_class=ob.object_class,candidate_box_index=ob.Index,confident_hip_hits=int(overlap.sum()),sitting_pose_hits=int((overlap&selected.pose_candidate.eq('sitting_pose')).sum()),upright_pose_hits=int((overlap&selected.pose_candidate.eq('upright_pose')).sum())))
  pd.DataFrame(hits,columns=['media_s','object_class','candidate_box_index','confident_hip_hits','sitting_pose_hits','upright_pose_hits']).to_csv(dest/'candidate_seat_associations.csv',index=False)
  # Store continuous image-space trajectory evidence without inventing m/s or standing states.
  trajectory=[]
  if len(F):
   for tid,g in F.groupby('track_id'):
    good=g.kp11_c.ge(.5)&g.kp12_c.ge(.5);g=g.loc[good].sort_values('t_s').copy()
    if len(g)<2:continue
    g['hip_x']=(g.kp11_x+g.kp12_x)/2;g['hip_y']=(g.kp11_y+g.kp12_y)/2
    dt=g.t_s.diff();delta=np.hypot(g.hip_x.diff(),g.hip_y.diff());g['hip_speed_px_per_media_s']=(delta/dt).where(dt.gt(0)&dt.le(1.))
    trajectory.append(g[['track_id','t_s','hip_x','hip_y','hip_speed_px_per_media_s']])
  (pd.concat(trajectory,ignore_index=True) if trajectory else pd.DataFrame(columns=['track_id','t_s','hip_x','hip_y','hip_speed_px_per_media_s'])).to_csv(dest/'image_trajectories.csv.gz',index=False)
  row=dict(clip_id=item.clip_id,folder=item.folder,encoded_duration_s=duration,sampled_frames=int(item.sampled_frames),detected_person_samples=int(item.person_samples),mean_detected_people=float(counts.detected_people.mean()),max_detected_people=int(counts.detected_people.max()),frames_with_2plus_people=int(counts.detected_people.ge(2).sum()),bench_candidate_boxes=int(O.object_class.eq('bench').sum()),chair_candidate_boxes=int(O.object_class.eq('chair').sum()),table_candidate_boxes=int(O.object_class.eq('dining table').sum()),candidate_sitting_hip_hits=sum(h['sitting_pose_hits'] for h in hits),pose_unknown_samples=int(F.pose_candidate.eq('unknown_pose').sum()) if len(F) else 0,person_samples_with_confident_hips=int((F.kp11_c.ge(.5)&F.kp12_c.ge(.5)).sum()) if len(F) else 0,seat_utilization_rate=None,standing_near_seats_duration=None,social_group_count=None,pedestrian_conflict_count=None)
  for c in ['sitting_pose','upright_pose','unknown_pose']:row[c+'_samples']=int(F.pose_candidate.eq(c).sum()) if len(F) else 0
  done.write_text(json.dumps(row,indent=2));summary.append(row)
  pd.DataFrame(summary).to_csv(out/'per_clip_research_summary.csv',index=False)
  print(f'RESEARCH {ix}/{len(ledger)} {item.clip_id}',flush=True)
 except Exception as ex:
  (dest/'error.json').write_text(json.dumps(dict(error=str(ex)),indent=2));print(f'RESEARCH FAILED {item.clip_id}: {ex}',flush=True)
if len(summary)==267:
 (out/'all_research_finished.json').write_text(json.dumps(dict(videos=len(summary),object_model_sha256=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),object_confidence=.25,object_sampling='1 Hz encoded media time',candidate_association='confident hip midpoint within detected bench/chair image box; not verified seating',physical_seat_inventory=False,paired_camera_accuracy=False),indent=2))
print('RESEARCH PASS COMPLETE',len(summary),'/267',flush=True)
