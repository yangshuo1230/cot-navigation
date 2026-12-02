"""Known-answer fixtures and end-to-end receipt validation, also used by queue."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path.cwd()/"src"))
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.render import context_prompt,render_task
from oracle import annotate


def fixtures():
    tok=Tokenizer()
    nodes=[tok.node_id(i) for i in range(7)]
    # At node 2 the search has to backtrack to 1; both 1 and 0 still have branches.
    adj=[[1,4],[2,3],[],[],[3,5],[],[]]
    edges=[(u,v) for u,vs in enumerate(adj) for v in vs]
    for proto in ("dfs_nodes","dfs_state"):
        row=render_task(tok,proto,0,context_prompt(tok,nodes,edges,0,6),adj,0,6,nodes)
        events=annotate(row,tok,proto)
        for e in events:
            assert all(0<=j<=e.q for js in e.routes.values() for j in js)
            if "next_token" in e.values:
                assert e.values["next_token"]==row.tokens[e.q+1]
        if proto=="dfs_nodes":
            e=next(e for e in events if e.phase=="backtrack")
            assert e.parent==nodes[1] and e.values["eligible"]=={nodes[0],nodes[1]}
            assert e.candidates==(nodes[3],) and e.values["multiple_ancestors"]
            assert tuple(e.routes["edge_read"])==(edges.index((1,3))*3+2,)
        else:
            stop=next(e for e in events if e.values.get("stop"))
            assert stop.phase=="stack" and row.tokens[stop.q+1]==tok.id("|")
            assert row.tokens[stop.routes["stop_marker"][0]]==tok.id("|")
            c=next(e for e in events if e.phase=="candidates" and e.parent==nodes[4])
            assert c.candidates==(nodes[5],) and nodes[3] in c.values["seen"]
            assert {row.tokens[j] for j in c.routes["edge_read"]}=={nodes[3],nodes[5]}


GROUPS={
 "N1":"role edge_count visit_index","N2":"source target hit","N3":"visited time",
 "N4":"eligible has_remaining route_selector4","N5":"parent best_time priorities",
 "N6":"candidate next_token route_edge_read","N7":"stop next_token",
 "S1":"phase role closed_field","S2":"cursor predecessor","S3":"source target old_action",
 "S4":"stack_members visited_members stack_len","S5":"current stack_many","S6":"raw_content stop popping_stack",
 "S7":"done mode","S8":"neighbor seen candidate","S9":"remaining printed candidate_cursor",
 "S10":"action has_candidate first_candidate","S11":"j E boundary_distance rank",
 "C1":"C1_source_0 C1_repair_0","C2":"route_edge_read","C3":"C3_value_destination C3_contribution_destination",
 "C4":"candidate"}


def verify_result(path):
    data=json.loads((path/"readouts.json").read_text())
    receipt=json.loads((path/"COMPLETE.json").read_text())
    groups={k:v.split() for k,v in GROUPS.items()
            if k[0] in ("C","S" if receipt["protocol"]=="dfs_state" else "N")}
    interventions=json.loads((path/"interventions.json").read_text())
    assert any(x.get("decomposition_checked") for x in interventions)
    assert any(x.get("interaction") is not None and "unrelated" in x["changes"] for x in interventions)
    for key,tasks in groups.items():
        for task in tasks:
            assert task in data["tasks"],(key,task)
    for name in ("C1_source_0","C3_value_destination","candidate","next_token"):
        assert data["tasks"][name]["status"]=="fit"
    assert data["tasks"]["candidate"]["cases"]
    assert set(json.loads((path/"train_graphs.json").read_text())).isdisjoint(json.loads((path/"test_graphs.json").read_text()))
    assert (path/"free_routes.json").is_file()
    assert json.loads((path/"selection.json").read_text())
    return groups


if __name__=="__main__":
    fixtures()
    for arg in sys.argv[1:]:
        print(verify_result(Path(arg)))
