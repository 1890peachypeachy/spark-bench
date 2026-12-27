import sys,subprocess as sp,os,time,json,urllib.request as url,concurrent.futures as cf,fcntl
from pathlib import Path
root=Path.home()/'ling33'
D=Path(__file__).resolve().parent
day=root/'day26'
C='ling33-tp4'
old='d26k5_il5'
arms=['d26k5_il5_opt1','d26k4_il5_opt1','d26k5_il5_b6656','d26k5_il5_opt1_fp8draft','d26k4_il5_opt1_fp8draft']
alias='ling33-alias.service'
hosts=['','spark@10.73.0.1','spark2@10.73.0.2','spark4@10.73.0.4']
U='http://127.0.0.1:8899'
model='Ling-3.3-flash'
def log(*a):
 print(time.strftime('%F %T'),*a,flush=True)
def run(r,cmd,t=60):
 return sp.check_output((['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=8',hosts[r],cmd] if r else ['bash','-ec',cmd]),text=True,timeout=t).strip()
def all4(fn):
 with cf.ThreadPoolExecutor(4) as e:return list(e.map(fn,range(4)))
def state(r):
 return run(r,"docker ps -a --filter 'name=^/ling33-tp4$' --no-trunc --format '{{.ID}} {{.Label \"arm\"}} {{.State}}'").split()
def idle():
 lines=url.urlopen(U+'/metrics',timeout=6).read().decode().splitlines()
 v=[float(l.split()[1]) for l in lines if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
 return v==[0,0]
def drain():
 for i in range(60):
  if idle():
   time.sleep(2)
   if idle():return
  time.sleep(2)
 raise RuntimeError('traffic after isolation')
def smoke():
 data=dict(model=model,messages=[dict(role='user',content='Return only the product of 17 and 23.')],temperature=0,max_tokens=20,chat_template_kwargs=dict(enable_thinking=False))
 ans=json.load(url.urlopen(url.Request(U+'/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'}),timeout=65))
 assert '391' in ans['choices'][0]['message']['content']
def pre():
 assert not (day/'STOP').exists()
 assert run(0,'systemctl --user is-active '+alias)=='active'
 states=all4(state)
 assert all(x[1:]==[old,'running'] for x in states),states
 checks=all4(lambda r:run(r,"set -e; cd ~/ling33/kit; test -f /var/tmp/models/ling33-runtime/READY; docker image inspect ling33-sparknet:v1 >/dev/null; bash -n launch-exp.sh; sha256sum launch-exp.sh exp/*il5* scheduler_il.py dspark_mla_fp8.py | sha256sum"))
 assert len(set(checks))==1
 smoke()
 log('preflight OK',checks[0])
 return [x[0] for x in states]
def archive(r):
 x=state(r)
 if not x:return
 assert x[0]==ids[r] or x[1] in arms,x
 if x[2]=='running':run(r,'docker stop -t 12 '+x[0])
 run(r,'docker rename '+x[0]+' ling-saved-'+x[0][:16])
def ready(arm):
 for i in range(180):
  if (day/'STOP').exists() and arm!=old:raise RuntimeError('stop requested')
  if i%3==0 and not all(x[1:]==[arm,'running'] for x in all4(state)):return False
  try:
   with url.urlopen(U+'/health',timeout=4) as resp:
    if resp.status==200:
     log(arm,'READY')
     return True
  except OSError:pass
  time.sleep(10)
 return False
def restore():
 if not (D/'isolated').exists():return
 log('restoring',old)
 if (D/'swapping').exists():
  all4(archive)
  time.sleep(12)
  for r in (1,2,3,0):
   run(r,'docker rename '+ids[r]+' '+C+' && docker start '+ids[r])
  assert ready(old)
 assert [x[0] for x in all4(state)]==ids
 smoke()
 run(0,'systemctl --user start '+alias)
 time.sleep(2)
 assert run(0,'systemctl --user is-active '+alias)=='active'
 log('RESTORED original containers, inference and alias')
 (D/'restored').touch()
def bench(arm):
 d=D/arm
 log(arm,'quality')
 with (d/'quality.log').open('w') as f:
  sp.run(['bash',str(D/'quality.sh'),str(d/'quality'),arm],stdout=f,stderr=sp.STDOUT,timeout=480,check=True)
 q=json.loads((d/'quality.json').read_text())
 failures=[t['id'] for t in q['results'] if not t['passed']]
 log(arm,'quality',q['passed'],q['total'],failures)
 if q['total']!=16 or set(failures)-{'math_03'}:return False
 for name,file,label in [('warm','hc26','warm'),('hc','hc26',arm),('lc','lc26',arm)]:
  log(arm,name)
  p=d/(name+'.log')
  with p.open('w') as f:
   sp.run(['python3','-u',str(day/(file+'.py')),U,label,model],timeout=1000,stdout=f,stderr=sp.STDOUT,check=True)
  res=json.loads(next(l[12:] for l in p.read_text().splitlines() if l.startswith('JSON_RESULT:')))
  if file=='hc26' and not (res['gate_math'] and res['gate_tool']):return False
  if name=='hc':log(arm,res['c1_mean'],res['pf16k_cold_tps'],res['conc'])
 (d/'complete').touch()
 return True
def main():
 global ids
 ids=pre()
 (D/'original.json').write_text(json.dumps(ids))
 (D/'isolated').touch()
 run(0,'systemctl --user stop '+alias,110)
 log('production alias stopped')
 drain()
 (D/old).mkdir()
 assert bench(old),'control failed'
 for arm in arms:
  if (day/'STOP').exists() or (D/'STOP').exists():break
  d=D/arm
  d.mkdir()
  if state(0) and state(0)[2]=='running':drain()
  (D/'swapping').touch()
  log('switching to',arm)
  all4(archive)
  time.sleep(12)
  for r in (1,2,3,0):
   log(arm,r,run(r,'bash ~/ling33/kit/launch-exp.sh '+str(r)+' '+arm,120)[:14])
  ok=ready(arm)
  def logs(r):
   (d/f'boot{r}.log').write_text(run(r,'docker logs --tail 600 ling33-tp4 2>&1'))
  all4(logs)
  if not ok:
   log(arm,'BOOT FAILED')
   if arm.endswith('fp8draft') and not any('out of memory' in p.read_text().lower() for p in d.glob('boot*')):continue
   raise RuntimeError(arm)
  if not bench(arm):log(arm,'quality rejected')
 log('sweep finished, restoring pending review')
if __name__=='__main__':
 lock=open(root/'lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if sys.argv[1]=='pre':pre()
 elif sys.argv[1]=='run':main()
 elif sys.argv[1]=='restore' and (D/'isolated').exists():
  ids=json.loads((D/'original.json').read_text())
  restore()
