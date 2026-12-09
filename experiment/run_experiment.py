import os
os.environ['HF_HUB_DISABLE_XET']='1'
import json,time,hashlib,sys,platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
import pandas as pd
import cv2

B=Path(__file__).resolve().parent
REV='bb37af4aba4b599e221c5af291b1fc1f293fc774'
MREV='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
LABELS=['pour','stir','take']
SHORT=['a person pouring','a person stirring','a person taking a cup or bowl']
RICH=[
 ['a person pouring contents from a tilted container into a cup or bowl',
  'a person transferring liquid or cereal between containers in a kitchen',
  'a person tipping a bottle or carton to fill a drinking vessel or bowl'],
 ['a person stirring the contents of a cup or bowl with a spoon',
  'a person mixing food or drink with circular spoon movements',
  'a hand holding a spoon inside a cup or bowl while mixing'],
 ['a person reaching for and picking up a cup or bowl',
  'a person grasping a container and lifting it from a kitchen surface',
  'a hand taking an empty cup or bowl to prepare food or drink'],
]
def fetch(task):
 url,dest=task;dest.parent.mkdir(exist_ok=True,parents=True)
 if dest.exists():return
 for attempt in range(3):
  try:
   with requests.get(url,stream=True,timeout=120) as r:
    r.raise_for_status()
    with dest.with_suffix(dest.suffix+'.partial').open('wb') as f:
     for chunk in r.iter_content(1024*1024):f.write(chunk)
   dest.with_suffix(dest.suffix+'.partial').replace(dest);return
  except Exception:
   if attempt==2:raise
   time.sleep(2)

def main():
 t0=time.time();(B/'raw').mkdir(exist_ok=True);(B/'clips').mkdir(exist_ok=True)
 fetch((f'https://huggingface.co/datasets/CVML-TueAI/Breakfast-Actions/resolve/{REV}/data/s1-00000-of-00001.parquet',B/'metadata.parquet'))
 df=pd.read_parquet(B/'metadata.parquet'); cases=[]
 for person in [f'P{i:02d}' for i in range(3,9)]:
  counts={c:0 for c in LABELS}
  for _,r in df.sort_values('video_path').iterrows():
   if r.participant!=person or r.camera!='cam01' or r.video.split('_')[-1] not in ['cereals','milk','tea']:continue
   for seg in r['labels']:
    lab=seg['label'];group='take' if lab in ['take_cup','take_bowl'] else 'pour' if lab.startswith('pour_') else 'stir' if lab.startswith('stir_') else None
    if group and counts[group]<2 and seg['end']-seg['start']>=16:
     counts[group]+=1;cases.append(dict(id=f'clip{len(cases)+1:03d}',person=person,source=r.video_path,original_label=lab,truth=group,start=int(seg['start']),end=int(seg['end'])))
 (B/'selection.json').write_text(json.dumps(cases,indent=2))
 tasks=[(f'https://huggingface.co/datasets/CVML-TueAI/Breakfast-Actions/resolve/{REV}/{src}',B/'raw'/Path(src).name) for src in sorted({c['source'] for c in cases})]
 print(f'Downloading {len(tasks)} videos for {len(cases)} annotated segments',flush=True)
 with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,tasks))
 modeldir=B/'model';names=['config.json','merges.txt','preprocessor_config.json','pytorch_model.bin','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json']
 print('Downloading frozen CLIP model',flush=True)
 with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,[(f'https://huggingface.co/openai/clip-vit-base-patch32/resolve/{MREV}/{n}',modeldir/n) for n in names]))
 import torch,transformers
 from transformers import CLIPModel,CLIPProcessor
 from PIL import Image
 torch.set_num_threads(4);torch.manual_seed(5630)
 print('Loading model',flush=True)
 model=CLIPModel.from_pretrained(modeldir).eval();proc=CLIPProcessor.from_pretrained(modeldir)
 texts=SHORT+sum(RICH,[])
 with torch.inference_mode():
  tf=model.get_text_features(**proc(text=texts,return_tensors='pt',padding=True));tf=tf.pooler_output if hasattr(tf,'pooler_output') else tf;tf=tf/tf.norm(dim=-1,keepdim=True)
 records=[]
 for case in cases:
  cap=cv2.VideoCapture(str(B/'raw'/Path(case['source']).name));fps=cap.get(cv2.CAP_PROP_FPS)
  # Annotations are 1-based boundaries; use interior frames and exclude shared endpoints.
  start=max(0,case['start']-1);end=min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),case['end']-1)
  idxs=np.linspace(start+.1*(end-start),start+.9*(end-start),4).astype(int)
  imgs=[]
  for idx in idxs:
   cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,frame=cap.read()
   if not ok:raise RuntimeError(f'Unreadable {case["id"]} frame {idx}')
   imgs.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
  with torch.inference_mode():
   vf=model.get_image_features(**proc(images=imgs,return_tensors='pt'));vf=vf.pooler_output if hasattr(vf,'pooler_output') else vf;vf=vf/vf.norm(dim=-1,keepdim=True);scores=(vf@tf.T).numpy()
  simple=scores[:,:3].mean(0);rich=scores[:,3:].reshape(4,3,3).mean((0,2))
  # Produce a real clip for the human task; preserve original temporal ordering and fps.
  w,h=imgs[0].size;dst=B/'clips'/f'{case["id"]}.avi'
  out=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'MJPG'),fps,(w,h))
  if not out.isOpened():raise RuntimeError('Video writer failed')
  cap.set(cv2.CAP_PROP_POS_FRAMES,start)
  for i in range(start,end):
   ok,f=cap.read()
   if not ok:raise RuntimeError('Clip extraction failed')
   out.write(f)
  out.release();cap.release()
  records.append(dict(**case,fps=fps,frame_indices=idxs.tolist(),duration=(end-start)/fps,
                      baseline_scores=simple.tolist(),semantic_scores=rich.tolist(),
                      baseline_prediction=LABELS[int(simple.argmax())],prediction=LABELS[int(rich.argmax())],
                      frame_prompt_scores=scores[:,3:].reshape(4,3,3).tolist(),
                      clip_sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
  print(f'Processed {len(records)}/{len(cases)}',flush=True)
  (B/'predictions.json').write_text(json.dumps(records,indent=2))
 summary={}
 for key in ['baseline_prediction','prediction']:
  conf=[[sum(r['truth']==a and r[key]==b for r in records) for b in LABELS] for a in LABELS]
  summary[key]={'correct':sum(r[key]==r['truth'] for r in records),'total':len(records),'confusion':conf}
 summary['changed']=sum(r['baseline_prediction']!=r['prediction'] for r in records)
 summary['labels']=LABELS;summary['elapsed_seconds']=time.time()-t0
 (B/'metrics.json').write_text(json.dumps(summary,indent=2))
 (B/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,transformers=transformers.__version__,cv2=cv2.__version__,model_revision=MREV,data_revision=REV,prompts_short=SHORT,prompts_semantic=RICH),indent=2))
 print('FINISHED '+json.dumps(summary),flush=True)
if __name__=='__main__':main()

