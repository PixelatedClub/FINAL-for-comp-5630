"""Local, offline participant task. Answers saved locally; no network calls."""
import json,time,random,hashlib,os
from pathlib import Path
from datetime import datetime,timezone
import tkinter as tk
from tkinter import ttk,messagebox
import cv2
from PIL import Image,ImageTk
B=Path(__file__).resolve().parent
class Study:
 def __init__(self,root):
  self.root=root;root.title('COMP 5630 — Activity interpretation pilot');root.geometry('1160x900');root.minsize(950,760)
  self.m=json.loads((B/'trial_manifest.json').read_text());self.cap=None;self.after_id=None;self.started=None
  self.frame=ttk.Frame(root,padding=20);self.frame.pack(fill='both',expand=True)
  self.home()
 def clear(self):
  if self.after_id:self.root.after_cancel(self.after_id);self.after_id=None
  if self.cap:self.cap.release();self.cap=None
  for w in self.frame.winfo_children():w.destroy()
 def home(self):
  self.clear()
  ttk.Label(self.frame,text='Activity interpretation pilot',font=('Segoe UI',24,'bold')).pack(anchor='w',pady=12)
  n=len(self.m['trials'])
  instructions=f'''You will watch {n} short kitchen-action clips and review a system prediction.
The system can be right or wrong. On some trials you will also see its score explanation.

For each clip:
1. Decide whether the system prediction is correct.
2. Choose the action you think the clip actually shows.

POUR: transfer contents from one container into another.
STIR: mix contents of a cup or bowl using a utensil.
TAKE: pick up a cup or bowl.
Choose “cannot tell” when the clip is genuinely unclear.

You may replay clips. Work independently, without discussing answers or reading
the experiment files. Complete each trial without interruptions; elapsed time is recorded.
There is no answer feedback. You can stop at any time. Responses stay on this computer.

Ethan: choose A. Dominic: choose B. You can take turns on the same computer.
A completed participant cannot restart; an interrupted session resumes unfinished trials.'''
  ttk.Label(self.frame,text=instructions,font=('Segoe UI',13),justify='left').pack(anchor='w',pady=15)
  self.person=tk.StringVar(value='A')
  ttk.Combobox(self.frame,textvariable=self.person,values=['A','B'],state='readonly',width=12).pack(anchor='w',pady=6)
  ttk.Button(self.frame,text='Start / resume my independent session',command=self.begin).pack(anchor='w',pady=15)
 def begin(self):
  self.p=self.person.get();(B/'responses').mkdir(exist_ok=True);self.file=B/'responses'/f'{self.p}.jsonl'
  previous=[json.loads(x) for x in self.file.read_text().splitlines() if x] if self.file.exists() else []
  self.done={r['case_id'] for r in previous};self.queue=[i for i in self.m['orders'][self.p] if self.m['trials'][i]['case']['id'] not in self.done]
  self.next_trial()
 def next_trial(self):
  self.clear()
  if not self.queue:
   ttk.Label(self.frame,text='Session saved. Thank you.',font=('Segoe UI',24,'bold')).pack(anchor='w',pady=20)
   ttk.Label(self.frame,text='Please do not discuss your answers until the other participant is finished.',font=('Segoe UI',14)).pack(anchor='w',pady=15)
   ttk.Button(self.frame,text='Return for the other participant',command=self.home).pack(anchor='w',pady=15)
   from analyze import analyze
   result=analyze()
   if result['complete']:
    ttk.Label(self.frame,text='Both sessions are complete. Results have been saved for analysis.',font=('Segoe UI',14)).pack(anchor='w',pady=15)
   return
  self.trial=self.m['trials'][self.queue[0]];self.case=self.trial['case'];self.condition=self.trial['condition_'+self.p]
  self.started=None;self.replays=0;self.watched=False;self.frame_count=0
  ttk.Label(self.frame,text=f"Participant {self.p} · Trial {len(self.done)+1} of {len(self.m['trials'])}",font=('Segoe UI',17,'bold')).pack(anchor='w')
  ttk.Label(self.frame,text='System prediction: '+self.case['prediction'].upper(),font=('Segoe UI',20,'bold')).pack(anchor='w',pady=8)
  upper=ttk.Frame(self.frame);upper.pack(fill='x')
  self.video=ttk.Label(upper);self.video.pack(side='left',anchor='n')
  self.details=tk.Text(upper,width=55,height=20,wrap='word',font=('Segoe UI',11),padx=12,pady=10)
  self.details.pack(side='left',fill='both',expand=True,padx=(15,0))
  if self.condition=='explanation':
   scores=self.case['semantic_scores'];frame_scores=self.case['frame_prompt_scores']
   lines=['MODEL SCORE EXPLANATION',
          'The model compares four sampled frames with action descriptions. It selects the largest mean cosine similarity (not a probability).','']
   for index in sorted(range(3),key=lambda i:-scores[i]):
    label=self.m['labels'][index];lines.append(f'{label.upper()} — mean similarity {scores[index]:.4f}')
    for j,prompt in enumerate(self.m['prompts'][index]):
     val=sum(f[index][j] for f in frame_scores)/4
     lines.append(f'  {val:.4f}: {prompt}')
    lines.append('')
   lines+=['Descriptions are candidate interpretations, not verified observations. This explains the score calculation, not the neural network’s internal reasoning.']
  else:lines=['Review the video and the system prediction, then answer below.']
  self.details.insert('1.0','\n'.join(lines));self.details.configure(state='disabled')
  ttk.Button(self.frame,text='Replay clip',command=self.replay).pack(anchor='w',pady=6)
  self.judgment=tk.StringVar();self.final=tk.StringVar()
  ttk.Label(self.frame,text='Is the system prediction correct?',font=('Segoe UI',13,'bold')).pack(anchor='w',pady=(7,2))
  row=ttk.Frame(self.frame);row.pack(anchor='w')
  for label,value in [('Correct','correct'),('Incorrect','incorrect'),('Cannot tell','uncertain')]:ttk.Radiobutton(row,text=label,variable=self.judgment,value=value).pack(side='left',padx=12)
  ttk.Label(self.frame,text='What action does the clip actually show?',font=('Segoe UI',13,'bold')).pack(anchor='w',pady=(10,2))
  row=ttk.Frame(self.frame);row.pack(anchor='w')
  for label in ['pour','stir','take','cannot tell']:ttk.Radiobutton(row,text=label.upper(),variable=self.final,value=label).pack(side='left',padx=12)
  self.submit=ttk.Button(self.frame,text='Save answer and continue',command=self.save,state='disabled');self.submit.pack(anchor='w',pady=12)
  self.status=ttk.Label(self.frame,text='Watch the clip once before submitting.');self.status.pack(anchor='w')
  self.cap=cv2.VideoCapture(str(B/'clips'/f'{self.case["id"]}.avi'))
  if not self.cap.isOpened():raise RuntimeError('Cannot open video')
  self.tick()
 def tick(self):
  ok,f=self.cap.read()
  if ok:
   h,w=f.shape[:2];im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB));im.thumbnail((480,360))
   self.photo=ImageTk.PhotoImage(im);self.video.configure(image=self.photo);self.frame_count+=1
   if self.started is None:self.started=time.perf_counter()
   self.after_id=self.root.after(max(1,round(1000/self.case['fps'])),self.tick)
  else:
   self.watched=True;self.submit.configure(state='normal');self.status.configure(text='Clip finished. You may replay, or submit your answers.');self.after_id=None
 def replay(self):
  if self.after_id:self.root.after_cancel(self.after_id);self.after_id=None
  self.cap.set(cv2.CAP_PROP_POS_FRAMES,0);self.replays+=1;self.tick()
 def save(self):
  if not self.judgment.get() or not self.final.get():messagebox.showinfo('Two answers needed','Choose a judgment and a final action before continuing.');return
  if not self.watched:return
  answer=dict(participant=self.p,case_id=self.case['id'],condition=self.condition,
              judgment=self.judgment.get(),final_label=self.final.get(),seconds=time.perf_counter()-self.started,
              replays=self.replays,utc=datetime.now(timezone.utc).isoformat(),
              manifest_sha256=hashlib.sha256((B/'trial_manifest.json').read_bytes()).hexdigest())
  with self.file.open('a',encoding='utf-8') as f:f.write(json.dumps(answer)+'\n');f.flush();os.fsync(f.fileno())
  self.done.add(self.case['id']);self.queue.pop(0);self.next_trial()
if __name__=='__main__':
 root=tk.Tk();Study(root);root.mainloop()
