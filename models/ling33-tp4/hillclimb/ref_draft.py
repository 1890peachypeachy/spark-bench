"""CPU reference of the Ling DSpark draft (plain torch) against engine dumps. Run in the image: python3 ref_draft.py dump.pt..."""
import sys, json, torch, torch.nn.functional as F
from safetensors import safe_open
torch.set_num_threads(12)
D="/models/Ling-3.3-flash-dspark/draft_model.safetensors"; T="/models/Ling-3.3-flash-NVFP4/"
f=safe_open(D,"pt"); W=lambda n:f.get_tensor("dspark."+n).float()
g=safe_open(T+"rest-global.safetensors","pt")
emb=g.get_slice("model.word_embeddings.weight"); head=g.get_tensor("lm_head.weight").float(); tn=g.get_tensor("model.norm.weight").float()
rms=lambda x,w:x/torch.sqrt(x.pow(2).mean(-1,keepdim=True)+1e-6)*w
cos=lambda a,b:round(F.cosine_similarity(a.flatten().float(),b.flatten().float(),dim=0).item(),4)
H,NO,RO,VD,KV=64,128,64,128,512
def rope(x,pos,neox):
    inv=20000000.0**(-torch.arange(0,RO,2).float()/RO); a=pos.float()[:,None]*inv; c,s=a.cos(),a.sin()
    while c.dim()<x.dim(): c,s=c.unsqueeze(1),s.unsqueeze(1)
    if neox:
        x1,x2=x.chunk(2,-1); return torch.cat([x1*c-x2*s,x2*c+x1*s],-1)
    x1,x2=x[...,::2],x[...,1::2]; return torch.stack([x1*c-x2*s,x2*c+x1*s],-1).flatten(-2)
def moe(l,x):
    p=f"layers.{l}.mlp."; s=torch.sigmoid(x@W(p+"gate.weight").T); b=s+W(p+"gate.expert_bias")
    grp=b.view(len(x),8,16); gs=grp.topk(2,-1)[0].sum(-1).topk(4,-1)[1]
    m=torch.zeros(len(x),8).scatter_(1,gs,1).unsqueeze(-1).expand(-1,-1,16).reshape(len(x),-1).bool()
    idx=b.masked_fill(~m,-1e9).topk(4,-1)[1]; w=s.gather(1,idx); w=w/w.sum(-1,keepdim=True)*2.5
    mlp=lambda q,v:(F.silu(v@W(q+"gate_proj.weight").T)*(v@W(q+"up_proj.weight").T))@W(q+"down_proj.weight").T
    out=mlp(p+"shared_experts.",x)
    for i in range(len(x)):
        for k in range(4): out[i]+=w[i,k]*mlp(p+f"experts.{idx[i,k]}.",x[i:i+1])[0]
    return out
for path in sys.argv[1:]:
    d=torch.load(path); n=len(d["ids"]); r=d["num_reqs"]
    if r!=1: print(path,"skip multi"); continue
    print(f"== {path} ctx={n} ctx_pos={d['ctx_pos'][:3].tolist()}..{d['ctx_pos'][-2:].tolist()} slots={d['slots'][:3].tolist()} q_ids={d['q_ids'].tolist()} q_pos={d['q_pos'].tolist()} draft={d['draft'].tolist()}")
    print("  aux norms",[round(a.norm(dim=-1).mean().item(),2) for a in d["aux"]],"last",round(d["last"].norm(dim=-1).mean().item(),2),"cos(norm(aux72),last)",cos(rms(d["aux"][-1],tn),d["last"]),"cos(aux72,last)",cos(d["aux"][-1],d["last"]))
    tl=(rms(d["aux"][-1],tn)@head.T).argmax(-1); nxt=d["ids"][1:]
    print("  target argmax from aux72 matches next id:",round((tl[:-1]==nxt).float().mean().item(),3),"last->",tl[-1].item(),"from last:",(d["last"][-1]@head.T).argmax().item())
    ctx=rms(torch.cat(d["aux"],-1)@W("target_proj.weight").T,W("target_norm.weight")); print("  ctx cos",cos(ctx,d["ctx"]))
    if d["ctx_pos"][0]!=0: print("  not a prefill; stop here"); continue
    qi=d["q_ids"]; qp=d["q_pos"]; h0=torch.stack([emb[int(i):int(i)+1][0].float() for i in qi])
    for neox in (False,True):
        h=h0.clone()
        for l in range(3):
            a=f"layers.{l}.attention."; kvw=W(a+"kv_a_proj_with_mqa.weight"); kn=W(a+"kv_a_layernorm.weight")
            def lat(x,pos): z=x@kvw.T; return rms(z[:,:KV],kn),rope(z[:,KV:],pos,neox)
            c,pe=lat(ctx,d["ctx_pos"]); e=d["kv"][l]
            print(f"  neox={neox} L{l} kv cos: c={cos(c,e[:,:KV])} pe={cos(pe,e[:,KV:])}",end="")
            x=rms(h,W(f"layers.{l}.input_layernorm.weight")); c2,pe2=lat(x,qp); C=torch.cat([c,c2]); P=torch.cat([pe,pe2])
            q=(rms(x@W(a+"q_a_proj.weight").T,W(a+"q_a_layernorm.weight"))@W(a+"q_b_proj.weight").T).view(-1,H,NO+RO)
            kb=W(a+"kv_b_proj.weight").view(H,NO+VD,KV); k=torch.einsum("hdk,nk->nhd",kb[:,:NO],C); v=torch.einsum("hdk,nk->nhd",kb[:,NO:],C)
            s=torch.einsum("qhd,nhd->hqn",q[...,:NO],k)+torch.einsum("qhd,nd->hqn",rope(q[...,NO:],qp,neox),P)
            o=torch.einsum("hqn,nhd->qhd",torch.softmax(s*(NO+RO)**-0.5,-1),v)*torch.sigmoid(x@W(a+"g_proj.weight").T).unsqueeze(-1)
            h=h+o.flatten(1)@W(a+"dense.weight").T; h=h+moe(l,rms(h,W(f"layers.{l}.post_attention_layernorm.weight"))); print(" |h|",round(h.norm(dim=-1).mean().item(),2))
        L=rms(h,W("final_layernorm.weight"))@head.T; w1,w2=W("markov_head.markov_w1.weight"),W("markov_head.markov_w2.weight")
        prev=int(qi[0]); out=[]
        for i in range(5): prev=int((L[i]+w2@w1[prev]).argmax()); out.append(prev)
        print(f"  neox={neox} REF draft={out} base-argmax={L.argmax(-1).tolist()}")
