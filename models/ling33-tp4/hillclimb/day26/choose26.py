from pathlib import Path
import json,sys
def assess(arm):
 p=Path('../arms')/arm
 def read(kind):return json.loads((p/(kind+'.log')).read_text().split('JSON_RESULT:')[-1])
 h,l=read('hc'),read('lc')
 assert h['label']==l['label']==arm
 assert h['gate_math'] and h['gate_tool'] and l['agent_edit']['correct_prefix']
 assert all(l[t]['needle_ok'] and l[t]['drafts']>0 for t in ['ctx32k','ctx80k','ctx128k'])
 if 'd26h' in arm:assert 'LING_HYBRID_DG' in (p/'hybrid.log').read_text()
 c=h['c1_mean']; pf=h['pf16k_cold_tps']; m=h['conc']['c16']['total_tps']; long=l['ctx128k']['decode_tps']
 assert c>=57.15 and h['c1_mtp_accept']>=3.35 and pf>=1613 and m>=169 and long>=32.26 and l['ctx128k']['cold_ttft']<90
 score=.45*c/60.16+.25*long/35.85+.15*pf/1792.6+.15*m/187.9
 print(arm,c,pf,m,long,score,file=sys.stderr)
 return score
best=(0.99,'orig5b12x')
for a in sys.argv[1:]:
 try:
  s=assess(a)
  if s>best[0]+(0 if best[1]=='orig5b12x' else .02):best=s,a
 except Exception as e:print(a,'rejected',repr(e),file=sys.stderr)
print(best[1])
