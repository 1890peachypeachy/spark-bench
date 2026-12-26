import json,sys,pathlib
root=pathlib.Path(sys.argv[1])
hc=(root/'hc.log').read_text()
assert 'math=True' in hc and 'tool=True' in hc and 'JSON_RESULT:' in hc
if root.name=='orig5':
    assert json.loads(hc.split('JSON_RESULT:')[-1])['c1_mtp_accept']>1.5
else:
    lc=json.loads((root/'lc.log').read_text().split('JSON_RESULT:')[-1])
    assert lc['agent_edit']['correct_prefix'] and all(lc[t]['needle_ok'] for t in ('ctx32k','ctx80k','ctx128k'))
