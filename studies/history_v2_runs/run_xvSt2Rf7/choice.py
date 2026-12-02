"""E3. Counterfactual legal-member choice under edge reversal and ID renaming."""
from common import *


def collect(groups,proto,m,tok):
    panels={}
    flip=lambda v:2*tok.node_lo+tok.n_node_tokens-1-v
    for sp,rows in groups.items():
        cases=[]
        for g,row,*_ in rows:
            t=row.tokens;p=row.prompt_len
            events=defaultdict(list)
            for e in annotate(row,tok,proto):
                cs=e.values.get("remaining",set())
                if len(cs)<2:continue
                phase=e.phase if proto=="dfs_nodes" else ("first" if not e.values["printed"] else "continuation")
                events[phase].append((e,sorted(cs)))
            if not events:continue
            pairs=[v for es in events.values() for v in es]
            end=max(e.q for e,_ in pairs)+1
            edges=[t[j:j+3] for j in range(0,p-4,3)]
            reordered=sum(reversed(edges),[])+t[p-4:end]
            renamed=[flip(v) if tok.node_lo<=v<tok.node_lo+tok.n_node_tokens else v for v in t[:end]]
            seqs=[t[:end],reordered,renamed]
            for variant,seq in enumerate(seqs):
                out=m(torch.tensor([seq]))[0].argmax(-1)
                pos={(seq[k-1],seq[k]):k for k in range(2,p-4,3)}
                for phase,es in events.items():
                    for e,cs in es:
                        ids=[flip(v) if variant==2 else v for v in cs]
                        u=flip(e.parent) if variant==2 else e.parent
                        order=np.array([pos[u,v] for v in ids]).argsort().argsort()
                        native=int(out[e.q]); winner=ids.index(native) if native in ids else -1
                        rank=np.argsort(ids).argsort()
                        features=np.stack((rank/(len(ids)-1),order/(len(ids)-1),
                                          rank==0,order==0),axis=1)
                        assert len(set(order))==len(ids)
                        cases.append(dict(g=g,q=e.q,phase=phase,var=variant,ids=cs,teacher=cs.index(t[e.q+1]),
                                          winner=winner,small=int(rank.argmin()),first=int(order.argmin()),
                                          x=features))
        panels[sp]=cases
    return panels


def run(proto,seed):
    tok,m,groups,manifest=panels(proto,seed)
    cases=collect(groups,proto,m,tok)
    # Fit to native choices on original training graphs, with equal graph weight.
    train=[r for r in cases["train"] if r["var"]==0 and r["winner"]>=0]
    cnt=defaultdict(int)
    for r in train:cnt[r["g"]]+=1
    gram=np.zeros((4,4)); rhs=np.zeros(4)
    for r in train:
        x=r["x"]; w=r["winner"]; d=x[w]-np.delete(x,w,axis=0)
        wt=1/(len(cnt)*cnt[r["g"]]*len(d))
        gram+=wt*d.T@d;rhs+=wt*d.sum(0)
    def correct(r,beta):
        score=r["x"]@beta
        top=np.isclose(score,score.max(),rtol=0,atol=1e-10)
        return float(top[r["winner"]]/top.sum())
    val=[r for r in cases["val"] if r["var"]==0 and r["winner"]>=0]
    choices=[np.linalg.solve(gram+lam*np.eye(4),rhs) for lam in (.01,.1,1)]
    ix=int(np.argmax([np.mean([correct(r,b) for r in val]) for b in choices]))
    beta=choices[ix];results={}
    for sp in ("old","confirm"):
        rows=cases[sp];events=[]
        for r in rows:
            w=r["winner"]
            e={k:v for k,v in r.items() if k!="x"}
            if w>=0:
                e.update(min_ok=int(w==r["small"]),first_ok=int(w==r["first"]),uniform=1/len(r["ids"]),
                         ranker=correct(r,beta),other=int(w not in (r["small"],r["first"])))
            events.append(e)
        results[sp]=events
    return dict(**manifest,beta=beta.tolist(),ridge=(.01,.1,1)[ix],rows=results)


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode(): save(sys.argv[3],run(sys.argv[1],int(sys.argv[2])))
