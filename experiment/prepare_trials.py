"""Freeze a balanced pilot manifest after inference, before human participation."""
import json,random,hashlib
from pathlib import Path
from run_experiment import LABELS,RICH
B=Path(__file__).resolve().parent
def main():
 if (B/'trial_manifest.json').exists():raise SystemExit('Manifest already frozen; refusing overwrite.')
 rows=json.loads((B/'predictions.json').read_text());rng=random.Random(5630)
 correct=[r for r in rows if r['prediction']==r['truth']]
 wrong=[r for r in rows if r['prediction']!=r['truth']]
 rng.shuffle(correct);rng.shuffle(wrong)
 chosen=[]
 for stratum in [correct[:6],wrong[:6]]:
  for i,r in enumerate(stratum):
   chosen.append(dict(case=r,condition_A='explanation' if i%2==0 else 'label_only',condition_B='label_only' if i%2==0 else 'explanation'))
 orders={}
 for participant,seed in [('A',5631),('B',5632)]:
  order=list(range(len(chosen)));random.Random(seed).shuffle(order);orders[participant]=order
 manifest=dict(seed=5630,labels=LABELS,prompts=RICH,trials=chosen,orders=orders,
               correct_cases=min(6,len(correct)),incorrect_cases=min(6,len(wrong)),
               prediction_file_sha256=hashlib.sha256((B/'predictions.json').read_bytes()).hexdigest())
 (B/'trial_manifest.json').write_text(json.dumps(manifest,indent=2))
 print(json.dumps({'trials_per_person':len(chosen),'correct_cases':manifest['correct_cases'],'incorrect_cases':manifest['incorrect_cases']}))
if __name__=='__main__':main()
