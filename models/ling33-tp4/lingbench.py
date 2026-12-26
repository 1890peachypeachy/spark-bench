import c1,sys,time,json,urllib.request,concurrent.futures as cf,statistics
base='http://127.0.0.1:8899'
def counts():
 lines=urllib.request.urlopen(base+'/metrics',timeout=5).read().decode().splitlines()
 return [sum(float(l.split()[-1]) for l in lines if l.startswith('vllm:'+k+'{')) for k in ['num_requests_running','num_requests_waiting','request_success_total']]
def run(i):
 return c1.stream_once(base,'Ling-3.3-flash',c1.PROMPTS[key],512 if n==1 else 256,0.,100)
for n in [1,4,8]:
 for key in (['prose','code','structured'] if n==1 else ['code']):
  good=[]
  for trial in range(10):
   while True:
    a,b,c=counts()
    if not a+b:break
    time.sleep(3)
   with cf.ThreadPoolExecutor(n) as pool:
    t=time.monotonic()
    results=list(pool.map(run,range(n)))
    dt=time.monotonic()-t
   time.sleep(.25)
   a,b,d=counts()
   if a+b or d-c!=n or min(r['tokens'] for r in results)<64:
    print('discard',n,key,a,b,d-c);continue
   rate=results[0]['decode_tok_s'] if n==1 else sum(r['tokens'] for r in results)/dt
   print(json.dumps(dict(n=n,key=key,warm=not good,rate=rate,rows=results)))
   good.append(rate)
   if len(good)==4:break
  if len(good)==4:print('MEDIAN',n,key,round(statistics.median(good[1:]),2))
  else:print('INCOMPLETE',n,key)
print('END')
