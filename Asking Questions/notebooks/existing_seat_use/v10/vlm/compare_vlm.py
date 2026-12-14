"""Compare model labels with the hand check and with the pipeline (state, DBSCAN group size).
python compare_vlm.py --model Qwen3-VL-4B-Instruct   (after run_qwen3vl.py; hand_* columns filled in samples/manifest.csv)
Writes outputs/compare_<model>.txt and outputs/labels_<model>.csv (numbers only, no images)."""
import argparse, json
from pathlib import Path
import pandas as pd
p = argparse.ArgumentParser(); p.add_argument('--model', default='Qwen3-VL-4B-Instruct'); a = p.parse_args()
H = Path(__file__).resolve().parent; M = pd.read_csv(H / 'samples/manifest.csv')
HL = next((x for x in [H / 'samples/hand_labels.csv', H / 'outputs/hand_labels.csv'] if x.exists()), None)   # from samples/label_tool.html; overrides the manifest's hand_* columns
if HL:
    M = M.drop(columns=[c for c in M if c.startswith('hand_')]).merge(pd.read_csv(HL), on='sid', how='left')
Q = pd.DataFrame([json.loads(l) for l in (H / f'outputs/qwen3vl_{a.model}.jsonl').open()])
D = M.merge(Q, on='sid', how='left'); D.drop(columns=['raw'], errors='ignore').to_csv(H / f'outputs/labels_{a.model}.csv', index=False)
L = [f'{a.model}: {Q.sid.nunique()} samples labelled, {int(Q.get("parse_error", pd.Series()).notna().sum())} unparsed']
for f in ['social_participation', 'individual_activity', 'human_human', 'human_environment']:
    L += ['', f'== {f}', 'model labels by pipeline state:', pd.crosstab(D[f], D.state).to_string()]
    h = D[f'hand_{f}'].fillna('').astype(str).str.strip(); k = h != ''
    if k.any():
        L += [f'hand-checked: {int(k.sum())}, agreement {(D.loc[k, f] == h[k]).mean():.0%}', pd.crosstab(h[k].rename('hand'), D.loc[k, f].rename('model')).to_string()]
L += ['', '== social_participation by DBSCAN group size at that frame', pd.crosstab(D.social_participation, D.dbscan_max_group_size.clip(upper=5)).to_string()]
(H / f'outputs/compare_{a.model}.txt').write_text('\n'.join(L)); print('\n'.join(L))
