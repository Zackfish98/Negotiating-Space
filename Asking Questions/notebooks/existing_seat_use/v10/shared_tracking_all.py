"""Apply repository GroundBasedTracker's real image-only branch + hue to every clip.
Cached neural detections are reused, never substituted by pilot results.
"""
import argparse,json,sys,importlib.util,time,warnings
from pathlib import Path
import cv2,numpy as np,pandas as pd
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--run',required=True);a=p.parse_args();ROOT=Path(a.repo).resolve();RUN=Path(a.run).resolve()
for sub in ['','Detection/processing','Detection/features','Naming_Behaviors']:sys.path.insert(0,str(ROOT/sub))
import tracking_utils as tu,feature_registry as fr
spec=importlib.util.spec_from_file_location('apply_rules',ROOT/'Naming_Behaviors/7.1_apply_rules.py');ar=importlib.util.module_from_spec(spec);spec.loader.exec_module(ar)
settings=json.loads((RUN/'settings.json').read_text());VIDEOS=Path(settings['videos'])
multi=dict(held_iou=.5,held_hue=.20,held_iou_no_hue=.7,start_untrusted=True,held_iou_margin=.15,swap_hue_max=.35,gate_wait_holds=True,no_rival_wait=False)
while True:
 try:L=pd.read_csv(RUN/'processing_ledger.csv')
 except pd.errors.EmptyDataError:time.sleep(2);continue
 for item in L.itertuples():
  if item.status not in ['complete','complete_with_decode_gaps']:continue
  d=RUN/'clips'/item.clip_id;dest=d/'shared_tracking';dest.mkdir(exist_ok=True);done=dest/'complete.json'
  if done.exists():continue
  try:
   raw=pd.read_csv(d/'detections.csv.gz');raw['conf']=raw.confidence
  except pd.errors.EmptyDataError:
   done.write_text(json.dumps(dict(clip_id=item.clip_id,assigned_detection_samples=0,unassigned_detection_samples=0,confirmed_tracklets=0)));continue
  except Exception as ex:
   (dest/'error.json').write_text(json.dumps(dict(error=str(ex))));continue
  try:
   hue=[None]*len(raw);groups=raw.groupby('source_frame').indices;cap=cv2.VideoCapture(str(VIDEOS/item.relative_path));idx=0
   while True:
    ok,img=cap.read()
    if not ok:break
    if idx in groups:
     ids=groups[idx];g=raw.iloc[ids];boxes=g[['x1','y1','x2','y2']].to_numpy();kp=g[[f'kp{k}_{s}' for k in range(17) for s in ['x','y','c']]].to_numpy().reshape(-1,17,3)
     for ri,hr in zip(ids,tu.hue_features(img,boxes,kp)):hue[ri]=hr
    idx+=1
   cap.release();assert all(x is not None for x in hue),'Missing decoded source frame for hue'
   H=pd.DataFrame(hue);pd.concat([raw[['frame','source_frame']],H],axis=1).to_csv(dest/'hue_features.csv.gz',index=False)
   sigs=tu.det_signatures(pd.concat([raw,H],axis=1));gnd=np.full((len(raw),2),np.nan);cov=np.full((len(raw),2,2),np.nan);stats={}
   ids,held=tu.run_groundbased(raw,gnd,cov,float(item.process_fps),sigs=sigs,multi=multi,stats=stats)
   raw['shared_track_id']=ids;raw['position_held']=held;raw.to_csv(dest/'detections_with_shared_tracks.csv.gz',index=False)
   valid=raw[raw.shared_track_id.ge(0)].copy();valid['track_id']=valid.shared_track_id
   if len(valid):
    F=pd.concat([fr.measure_frames(t,float(item.process_fps),cam=None) for _,t in valid.groupby('track_id')],ignore_index=True)
    F['pose_candidate']=np.select([F.hip_angle.between(30,125),F.hip_angle.ge(130)],['sitting_pose','upright_pose'],default='unknown_pose');F.to_csv(dest/'features_frames.csv.gz',index=False)
    tracks=pd.DataFrame({'track_id':F.track_id.unique()})
    for name in ['Sitting','Standing']:
     rule=json.loads((ROOT/'Behaviors'/name/'rules.json').read_text());w,e=ar.windowed_rule(rule,F,tracks,ar.parse_expressions(rule),float(item.process_fps))
     w.to_csv(dest/f'{name}_windows.csv',index=False);e.to_csv(dest/f'{name}_episodes.csv',index=False)
   result=dict(clip_id=item.clip_id,assigned_detection_samples=int((ids>=0).sum()),unassigned_detection_samples=int((ids<0).sum()),confirmed_tracklets=int(pd.Series(ids[ids>=0]).nunique()),tracker='shared tu.run_groundbased; actual image-only branch; shared hue signatures',multi=multi,ground_positions_available=False)
   done.write_text(json.dumps(result,indent=2));print('SHARED TRACKING',item.clip_id,json.dumps(result),flush=True)
  except Exception as ex:
   import traceback
   (dest/'error.json').write_text(json.dumps(dict(error=str(ex),traceback=traceback.format_exc()),indent=2));print('SHARED ERROR',item.clip_id,str(ex),flush=True)
 completed=list((RUN/'clips').glob('*/shared_tracking/complete.json'))
 if len(completed)==267:
  pd.DataFrame([json.loads(x.read_text()) for x in completed]).to_csv(RUN/'shared_tracking_summary.csv',index=False)
  (RUN/'shared_tracking_finished.json').write_text(json.dumps(dict(videos=len(completed),ground_calibration=False,multi=multi),indent=2));break
 time.sleep(10)
print('ALL SHARED TRACKING FINISHED',flush=True)
