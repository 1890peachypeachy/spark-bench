from pathlib import Path
r=Path.home()/'ling33'
exp=r/'kit/exp'
src=(exp/'orig5b12x.env').read_text().replace('5f452e1','7516999').replace('Dec 24','Dec 26')
for arm,extra in [('d26k5',''),('d26s32','SEQS=32'),('d26h128','128'),('d26h1024','1024')]:
 if extra.isdigit():
  extra='ENVS+=(VLLM_USE_DEEP_GEMM_E8M0=1 LING_CUTOFF='+extra+')\nMOUNTS+=("$here/hybrid1225.py:/pin/vllm/model_executor/kernels/linear/fp8/b12x.py:ro")'
 (exp/(arm+'.env')).write_text(src+'\n'+extra+'\n')
lc=(r/'lc_bench.py').read_text()
lc=lc.replace('def longctx(','''from hc_bench import get_metrics
def accepted():
    m=get_metrics()
    return (m["vllm:spec_decode_num_drafts_total"],m["vllm:spec_decode_num_accepted_tokens_total"])
def longctx(''').replace('    warm = stream','    d,a=accepted()\n    warm = stream').replace('    return {"prompt_toks": cold','    e,b=accepted()\n    return {"drafts":e-d,"accept":round(1+(b-a)/(e-d),3) if e>d else None,"prompt_toks": cold')
Path('lc26.py').write_text(lc)
s=(r/'run_arms.sh').read_text()
s=s.replace('$R/STOP','$R/day26/STOP').replace('$R/lc_bench.py','$R/day26/lc26.py').replace('python3 -u','PYTHONPATH=$R timeout 900 python3 -u')
s=s.replace('  PYTHONPATH=$R timeout 900 python3 -u $R/hc_bench.py $U warm','  if [[ $arm == restore26* ]];then exit 0; fi\n  PYTHONPATH=$R timeout 900 python3 -u $R/hc_bench.py $U warm')
s=s.replace('drain || break','drain || exit 2').replace('stop_all; continue','stop_all; exit 3')
Path('run26.sh').write_text(s)
hc=(r/'hc_bench.py').read_text().replace('else [4, 8, 16]','else [4, 8, 16, 32]')
assert '8, 16, 32' in hc
Path('hc26.py').write_text(hc)
Path('run26.sh').write_text(s.replace('$R/hc_bench.py','$R/day26/hc26.py'))
