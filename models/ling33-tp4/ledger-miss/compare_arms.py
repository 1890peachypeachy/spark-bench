import json,itertools
arms=["c28_a","c28_a2","c28_b7168","c28_csa128","c28_prob"]
D={a:json.load(open(f"{a}/bench.json"))["sections"] for a in arms}
c={a:{(r["cat"],r["i"],r["seed"]):(r["ct"],r["drafts"],r["accepted"],tuple(r["accepted_pos"])) for r in D[a]["c1_t0"]["data"]} for a in arms}
print("c1_t0 rows per arm",len(c["c28_a"]))
for x,y in itertools.combinations(arms,2):
    d=[k for k in c[x] if c[x][k]!=c[y][k]]
    print(x,y,"differ",len(d),"/",len(c[x]))
for k in c["c28_a"]:
    print(k[:2],[c[a][k][1:3] for a in arms])
tot=[0,0]
def walk(o):
    if isinstance(o,dict):
        if "want" in o and "hits" in o: yield o
        for v in o.values(): yield from walk(v)
    elif isinstance(o,list):
        for v in o: yield from walk(v)
for a in arms:
    rows=list(walk(D[a])); h=[r for r in rows if r["hits"]>0]
    print(a,"asks",len(rows),"with hits",len(h),"wrong",[(r["want"],r["ans"]) for r in rows if not r["ok"]])
