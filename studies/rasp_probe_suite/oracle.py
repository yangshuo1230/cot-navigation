"""Prefix-indexed labels. Positions are zero based and predict token q+1."""
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Event:
    q: int
    phase: str
    values: dict = field(default_factory=dict)
    routes: dict = field(default_factory=dict)
    candidates: tuple = ()
    edges: tuple = ()
    parent: int = -1


def annotate(row, tok, protocol):
    t, p = row.tokens, row.prompt_len
    names = row.meta["node_token"]
    src, target = t[p-3:p-1]
    edge_positions = range(2, p-4, 3)
    adj = defaultdict(list)
    incoming = defaultdict(list)
    for j in edge_positions:
        adj[t[j-1]].append(t[j])
        incoming[t[j]].append(j)
    events = []
    def add(q, kind, **values):
        e = Event(q, kind, values)
        events.append(e)
        return e
    total_nodes=0
    for j in range(p):
        role = ("marker","edge_source","edge_target")[j%3] if j<p-4 else ("query","source","target","bar")[j-p+4]
        total_nodes+=int(t[j] in names)
        add(j,"syntax",role=role, edge_count=min(j//3+1,len(edge_positions)),
            query_count=int(j>=p-4), bar_count=int(j==p-1),
            node_count=total_nodes)
    def candidates(e, u, vis, available, printed=()):
        e.parent, e.candidates = u, tuple(available)
        e.edges = tuple(j for j in edge_positions if t[j-1]==u and t[j] in available)
        e.values.update(neighbor=set(adj[u]),seen=set(vis),candidate=set(available),
                        printed=set(printed),remaining=set(available)-set(printed))
        e.routes["edge_read"] = tuple(j for j in edge_positions if t[j-1]==u and
                                       (protocol=="dfs_state" or t[j] not in vis))
    first = add(p-1,"init",source=src,target=target,next_token=t[p])
    first.routes["source"] = [p-3]
    if protocol=="dfs_nodes":
        history = []
        for q in range(p,row.answer_index):
            history.append(t[q])
            vis = set(history)
            left = {u for u in names if any(v not in vis for v in adj[u])}
            eligible = [u for u in history if u in left]
            parent = eligible[-1] if eligible else -1
            hit = history[-1]==target
            cs = [v for v in adj[parent] if v not in vis]
            if not hit and cs:
                assert t[q+1] in cs
            else:
                assert t[q+1]==tok.label_id(int(hit))
            phase = "found" if hit else "exhaust" if not cs else "expand" if parent==t[q] else "backtrack"
            e = add(q,phase,source=src,target=target,hit=hit,visit_index=len(vis),
                    role="trace_node",node_count=2*len(edge_positions)+2+len(vis),
                    visited=vis,time={u:i+1 for i,u in enumerate(history)},has_remaining=left,
                    eligible=set(eligible),parent=parent,best_time=history.index(parent)+1 if parent>=0 else None,
                    priorities={u:i+1 for i,u in enumerate(history) if u in eligible},
                    next_token=t[q+1],stop=hit or not cs,multiple_ancestors=len(eligible)>1)
            e.routes.update(target=[p-2],history=list(range(p,q+1)),
                            selector4=[j for j in edge_positions if t[j] not in vis],
                            parent=[p+history.index(parent)] if parent>=0 else [])
            if not hit and cs:
                candidates(e,parent,vis,cs)
                e.values["any_before_id"]={v for v in names if any(c<v for c in cs)}
        add(row.answer_index,"answer",next_token=t[-1])
        return events
    start = p
    previous = None
    for rid,step in enumerate(row.meta["reference_steps"]):
        stack,vis,cs = ([names[x] for x in seq] for seq in (step.stack,step.visited,step.cands))
        current = stack[-1]
        fields = {}
        for phase,items in (("stack",stack),("visited",vis),("candidates",cs)):
            a=start
            b=a+len(items)
            assert t[a:b]==items and t[b]==tok.id("|")
            fields[phase]=(a,b)
            for k in range(len(items)+1):
                q=a+k-1
                e=add(q,phase,record=rid,phase=phase,rank=k,cursor=t[q] if k else -1,
                      next_token=t[q+1],close=k==len(items),current=current,stack_many=len(stack)>1,
                      stack_members=set(stack),visited_members=set(vis),stack_len=len(stack),visited_len=len(vis),
                      stack_slots=dict(enumerate(stack)),visited_slots=dict(enumerate(vis)),
                      p1=t[q-1],p2=t[q-2],bar_count=t[:q+1].count(tok.id("|")))
                e.values["plan_branch"]="candidate" if phase=="candidates" else "initialize" if not rid else "copy"
                if phase=="candidates":
                    candidates(e,current,vis,cs,items[:k])
                    e.values.update(candidate_cursor=t[q] if k else -1,
                                    any_before_id={v for v in names if any(c<v for c in cs[k:])})
                    e.routes.update(stack_close=[fields["stack"][1]],visited=list(range(*fields["visited"])))
                elif previous is None:
                    e.routes["source"]=[p-3]
                    e.values["source"]=src
                else:
                    old,act,arg,actpos=previous
                    oa,ob=old[phase]
                    j=min(oa+k,ob)
                    done=act=="PUSH" and k>ob-oa
                    popping=act=="POP" and phase=="stack"
                    stop=popping and j==ob-1
                    e.values.update(old_action=act,old_arg=arg,popping_stack=popping,
                                    stop=stop,done=done,j=j-q,E=ob-q,boundary_distance=ob-j,
                                    mode="close" if k==len(items) else "append" if k==ob-oa else "copy",
                                    raw_content={t[j],tok.id("|")} if stop else {t[j]} if not done else set(),
                                    pointer_cursor=t[q] if k else -1)
                    e.routes.update(old_action=[actpos],old_arg=[actpos+1] if arg is not None else [],
                                    successor=[] if done else [j],stop_marker=[ob] if stop else [])
                if k<len(items):
                    storage=add(a+k,"field_storage",field=phase,record=rid,field_rank=k+1,
                                predecessor=items[k-1] if k else -1,stored_value=items[k],record_slot=k+1)
                else:
                    add(b,"closed_field",closed_field=phase,record=rid,
                        predecessor=items[-1] if items else -1,
                        stop_predecessor=items[-2] if phase=="stack" and len(items)>1 else None)
            start=b+1
        q=start-1
        act=step.action
        assert t[start]==tok.id("<"+act+">")
        e=add(q,"action",current=current,target=target,hit=current==target,has_candidate=bool(cs),
              stack_many=len(stack)>1,action=act,first_candidate=cs[0] if cs else None,next_token=t[q+1])
        e.routes.update(target=[p-2],stack_close=[fields["stack"][1]],
                        first_candidate=[fields["candidates"][0]] if cs else [])
        arg=cs[0] if act=="PUSH" else None
        previous=(fields,act,arg,start)
        if arg is not None:
            e=add(start,"argument",first_candidate=arg,next_token=arg)
            e.routes["first_candidate"]=[fields["candidates"][0]]
        start+=1+int(arg is not None)
        assert t[start]==tok.id(";")
        add(start-1,"delimiter",next_token=t[start])
        start+=1
    assert start==row.answer_index
    add(start-1,"decision",old_action=act,next_token=t[start])
    add(start,"answer",next_token=t[start+1])
    return events
