"""Frozen held-out error panels and source-likelihood audit for crossover training."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cot_navigation.experiments import scheduler
from cross_depth import HISTORICAL
from crossover_train import BASE_STEP, DEPTHS, SEEDS


def run(out, depth, seed):
    import numpy as np
    import torch

    from cot_navigation.analysis.common import AnalysisModel
    from cot_navigation.data.mine_natural_candidates import complete_fields
    from cot_navigation.data.mistakes import records
    from cot_navigation.data.natural_mistakes import describe_error
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.evaluation.mistakes import evaluate_cases
    from cot_navigation.evaluation.rollout import pad_rows
    from cot_navigation.models.compiled_inference import CompiledInference
    from cot_navigation.training.checkpoint import load_checkpoint

    torch.set_num_threads(2)
    base = HISTORICAL / f"l{depth}_p0/s{seed}"
    reference = AnalysisModel(dict(run=str(base), checkpoint_name="latest.pt",
                                   checkpoint_step=BASE_STEP), ROOT)
    cfg, tok, store = reference.cfg, reference.tok, reference.store
    prepared = ScalePreparedRows(store, cfg, tok)
    model = CompiledInference(reference.model).eval()
    work = out / "heldout" / f"l{depth}_s{seed}"
    work.mkdir(parents=True, exist_ok=True)

    def positions(split):
        items = []
        for q in store.indices(split):
            q = int(q)
            rng = np.random.default_rng(1997+q)
            row = prepared.row(q, int(rng.integers(prepared.variants(q))))
            recs = records(row,tok)
            for j in sorted(rng.choice(len(recs), min(12,len(recs)), replace=False)):
                rec = recs[j]
                lo,hi=rec["spans"]["cands"]
                items.append((q,row,rec,lo,hi))
        return sorted(items,key=lambda item:item[3])

    def completions(net, items):
        for i in range(0,len(items),32):
            batch=items[i:i+32]
            yield from complete_fields(net,[row.tokens[:lo] for _,row,_,lo,_ in batch],
                                       tok,cap=net.max_seq_len)

    def wrong(rec, result):
        pred,reason=result
        return reason=="closed" and describe_error(rec["cands"],pred,(),()) is not None

    panel = work/"repair_cases.json"
    if panel.exists():
        payload=json.loads(panel.read_text())
        assert payload["checkpoint"]==reference.checkpoint
        cases=payload["cases"]
    else:
        selected={}
        items=positions("test")
        for (q,row,rec,lo,hi),result in zip(items,completions(model,items),strict=True):
            if q in selected or not wrong(rec,result):
                continue
            action=rec["action_start"]
            pred=result[0]
            selected[q]=dict(query=q,label=row.label,field="cands",
                bad=row.tokens[:lo]+pred+row.tokens[hi:action],
                clean=row.tokens[:action],expected=row.tokens[rec["start"]:rec["end"]])
        cases=list(selected.values())
        if {c["label"] for c in cases}!={0,1}:
            raise ValueError("repair panel has insufficient label support")
        scheduler.write_json(panel,dict(checkpoint=reference.checkpoint,
                             fingerprint=store.fingerprint,cases=cases))
    print("Repair panel",depth,seed,dict(Counter(c["label"] for c in cases)),flush=True)

    audit_path=work/"source_likelihood.json"
    if not audit_path.exists():
        items=positions("val")
        donors=[]
        routing=[[],[]]
        for i,(q,*_) in enumerate(items):
            variant=int(np.random.default_rng(1997+q).integers(prepared.variants(q)))
            routing[(q+variant)%2].append(i)
        predictions=[]
        for d in DEPTHS:
            outputs=[None]*len(items)
            for s,indices in enumerate(routing):
                donor=HISTORICAL/f"l{d}_p0/s{s}"
                am=AnalysisModel(dict(run=str(donor),checkpoint_name="latest.pt",
                                      checkpoint_step=BASE_STEP),ROOT)
                assert am.tok.hash()==tok.hash()
                net=CompiledInference(am.model).eval()
                for i,value in zip(indices,completions(net,[items[i] for i in indices]),strict=True):
                    outputs[i]=value
                donors.append(dict(depth=d,seed=s,**am.checkpoint))
                del am,net
            predictions.append(outputs)
        a,b=predictions
        examples=[]
        for item,x,y in zip(items,a,b,strict=True):
            q,row,rec,lo,_=item
            if wrong(rec,x) and wrong(rec,y) and sorted(x[0])!=sorted(y[0]):
                examples.append((q,row.label,row.tokens[:lo],x[0],y[0]))
        sums=defaultdict(float); n=Counter(); wins=Counter()
        with torch.inference_mode():
            for start in range(0,len(examples),16):
                block=examples[start:start+16]
                flat=[(q,y,prefix,pred+[tok.id("|")],d)
                      for q,y,prefix,a,b in block for d,pred in zip(DEPTHS,(a,b),strict=True)]
                tokens,_=pad_rows([prefix+target for _,_,prefix,target,_ in flat],tok.pad,"cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=model(tokens)
                scores=[]
                for i,(_,y,prefix,target,d) in enumerate(flat):
                    local=logits[i,len(prefix)-1:len(prefix)+len(target)-1].float().log_softmax(-1)
                    score=float(local.gather(-1,torch.tensor(target,device=local.device)[:,None]).mean())
                    sums[d,y]+=score;n[d,y]+=1;scores.append(score)
                for i,(_,y,*_) in enumerate(block):
                    wins[y]+=scores[2*i+(depth==9)]>scores[2*i+(depth==6)]
        scheduler.write_json(audit_path,dict(checkpoint=reference.checkpoint,
            fingerprint=store.fingerprint,donors=donors,
            pairs=len(examples), independent_queries=len({q for q,*_ in examples}),
            by_label={str(y):dict(n=n[6,y],same_depth_wins=wins[y],
                donor6_mean=sums[6,y]/n[6,y] if n[6,y] else None,
                donor9_mean=sums[9,y]/n[9,y] if n[9,y] else None) for y in (0,1)}))
        print("Likelihood panel",depth,seed,len(examples),flush=True)
    cohort=json.loads((out/"cohort.json").read_text())
    models=[m for m in cohort["models"] if m["layers"]==depth and m["seed"]==seed]
    for name,checkpoint,step in [("base",base/"checkpoints/latest.pt",BASE_STEP)]+[
        (m["training_arm"],Path(m["run"])/"checkpoints/latest.pt",m["expected_final_step"]) for m in models]:
        from cot_navigation.data.shards import file_sha256
        dest=work/f"{name}_repair.json"
        if dest.exists():
            continue
        blob=load_checkpoint(checkpoint,map_location="cpu")
        assert blob["step"]==step
        reference.model.load_state_dict(blob["model"])
        groups={"all":cases, **{str(y):[c for c in cases if c["label"]==y] for y in (0,1)}}
        combined=evaluate_cases(model,cases,cfg,tok)
        # Keep label splits in separate scorings to preserve standard evaluator semantics.
        results={"all":combined}
        for y in (0,1):
            results[str(y)]=evaluate_cases(model,groups[str(y)],cfg,tok)
        scheduler.write_json(dest,dict(step=step,checkpoint_sha256=file_sha256(checkpoint),results=results))
        print("Repair",depth,seed,name,combined["overall"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--depth",type=int,choices=DEPTHS,required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    args=parser.parse_args()
    os.chdir(ROOT)
    run(args.out.resolve(),args.depth,args.seed)
