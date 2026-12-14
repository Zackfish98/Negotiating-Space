"""Label vlm/samples/ with Qwen3-VL (Scenario 1 Social Participation, Scenario 2 L3 Activity).
Run on the Mac (Apple GPU, mps), not in the Linux VM:
  pip install -U "transformers>=4.57" torch accelerate pillow pandas
  python run_qwen3vl.py --model Qwen/Qwen3-VL-4B-Instruct        # 2B for speed, 8B for quality
Each sample = two images (full frame with the person in a RED box; a zoomed crop) + the label definitions
in labels.json. The model answers JSON with one label per field, a confidence (0-1) and a short reason.
Output: vlm/outputs/qwen3vl_<model>.jsonl (one line per sample; raw text kept when JSON fails).
Untested in this session: the model could not be downloaded here (no Hugging Face access)."""
import argparse, json, re, time
from pathlib import Path
import pandas as pd, torch
from transformers import AutoModelForImageTextToText, AutoProcessor
p = argparse.ArgumentParser(); p.add_argument('--model', default='Qwen/Qwen3-VL-4B-Instruct'); p.add_argument('--limit', type=int, default=0)
p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu'); a = p.parse_args()
HERE = Path(__file__).resolve().parent; S = HERE / 'samples'; O = HERE / 'outputs'; O.mkdir(exist_ok=True)
LAB = json.loads((HERE / 'labels.json').read_text())
defs = '\n'.join(f'{field}:\n' + '\n'.join(f'  - {k}: {v}' for k, v in opts.items()) for field, opts in LAB.items())
PROMPT = f"""You are annotating CCTV-style footage of a public park in winter (Columbus Park, Chinatown, New York).
The scene centres on a chess table with benches; older adults often play or watch board games there.
Image 1 is the full frame; the person to annotate is inside the RED box (grey boxes are other people).
Image 2 is a zoomed crop of the same person.
Judge ONLY the person in the red box, using what is visible in this single moment and the people around them.
Choose exactly one option per field:
{defs}
Answer with JSON only, no other text:
{{"social_participation": "...", "individual_activity": "...", "human_human": "...", "human_environment": "...", "confidence": 0.0, "reason": "one short sentence"}}"""
dtype = torch.float16 if a.device in ('mps', 'cuda') else torch.float32
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
proc = AutoProcessor.from_pretrained(a.model)
M = pd.read_csv(S / 'manifest.csv'); M = M.head(a.limit) if a.limit else M
out = O / f"qwen3vl_{a.model.split('/')[-1]}.jsonl"; done = {json.loads(l)['sid'] for l in out.open()} if out.exists() else set()
with out.open('a') as fh:
    for r in M.itertuples():
        if r.sid in done: continue
        msg = [{"role": "user", "content": [{"type": "image", "image": str(S / f'{r.sid}_frame.jpg')},
                                           {"type": "image", "image": str(S / f'{r.sid}_crop.jpg')},
                                           {"type": "text", "text": PROMPT}]}]
        t0 = time.time()
        x = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(a.device)
        with torch.no_grad(): y = model.generate(**x, max_new_tokens=200, do_sample=False)
        text = proc.batch_decode(y[:, x['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r'\{.*\}', text, re.S); rec = {'sid': r.sid, 'model': a.model, 'seconds': round(time.time() - t0, 1), 'raw': text}
        try:
            j = json.loads(m.group(0)); rec.update({k: j.get(k) for k in ['social_participation', 'individual_activity', 'human_human', 'human_environment', 'confidence', 'reason']})
            for k in LAB:
                if rec.get(k) not in LAB[k]: rec[f'{k}_invalid'] = rec.get(k); rec[k] = 'unclear'
        except Exception as ex:
            rec['parse_error'] = str(ex)
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush(); print(r.sid, rec.get('social_participation'), rec.get('individual_activity'), rec['seconds'], 's', flush=True)
print('done ->', out)
