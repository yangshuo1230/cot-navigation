"""Order-independent clean DFS audit with first semantic error positions.

Indices are zero-based within generated CoT, never a reference-token prefix.
Budget termination is a separate event; earlier semantic errors take precedence.
"""
from cot_navigation.protocols.trace_audit import explicit_node_error, validate_trace

def audit_clean_trace(tokens,label,protocol,adj,src,dst,tok,budget_terminated=False):
    budget=bool(budget_terminated or (tok.stoi.get('<STOP>') in tokens))
    def result(error=None,pos=None,step=None):
        return dict(valid=error is None,first=None if error is None else
                    dict(kind=error,token_index0=pos,search_step0=step),
                    budget_terminated=budget,position_convention='zero_based_generated_cot')
    def end_error(pos,step):
        return result('budget_termination' if budget else 'early_stop',pos,step)
    if protocol in ('bfs_nodes','bfs_nodes_expand'):
        from cot_navigation.protocols.bfs_expand import expansion_error, node_error
        replay = expansion_error if protocol == 'bfs_nodes_expand' else node_error
        return result(*replay(tokens,label,adj,src,dst,tok,budget))
    if protocol == 'dfs_nodes_backtrack':
        error, pos = explicit_node_error(tokens, label, adj, src, dst, tok, budget)
        return result(error, pos, pos)
    if protocol not in ('dfs_state','dfs_nodes','bfs_state'):
        check=validate_trace(tokens,label,protocol,adj,src,dst,tok)
        return result(None if check['valid'] else check.get('error','unknown'),None,None)
    stack,visited=[src],[src];seen={src}
    if protocol=='dfs_nodes':
        if not tokens:return end_error(0,0)
        for i,node in enumerate(tokens):
            if node==tok.stoi.get('<STOP>'):return end_error(i,i)
            if node not in adj:return result('non_node_token',i,i)
            if i==0:
                if node!=src:return result('wrong_start',i,i)
                continue
            if tokens[i-1]==dst:return result('goal_stop_error',i,i)
            if node in seen:return result('repeated_node',i,i)
            while stack and not (set(adj[stack[-1]])-seen):stack.pop()
            if not stack:return result('continued_after_exhaustion',i,i)
            if node not in adj[stack[-1]]:
                kind='skipped_unexplored_branch' if any(node in adj[u] for u in stack[:-1]) else 'non_edge'
                return result(kind,i,i)
            stack.append(node);seen.add(node)
        if tokens[-1]==dst:return result() if label==1 else result('terminal_inconsistent',len(tokens),len(tokens))
        while stack and not (set(adj[stack[-1]])-seen):stack.pop()
        return result() if not stack and label==0 else end_error(len(tokens),len(tokens))
    head=0 if protocol=='bfs_state' else -1
    cursor=0;step=0;terminal=None
    def missing():
        return result('budget_termination' if budget else 'unfinished_record',cursor,step)
    def at_end():
        return cursor>=len(tokens) or tokens[cursor]==tok.stoi.get('<STOP>')
    while cursor<len(tokens):
        if tokens[cursor]==tok.stoi.get('<STOP>'):return end_error(cursor,step)
        if terminal is not None:return result('goal_stop_error' if terminal=='FOUND' else 'continued_after_exhaustion',cursor,step)
        for field,kind in [(stack,'frontier_mismatch'),(visited,'visited_mismatch')]:
            for expected in [*field,tok.id('|')]:
                if at_end():return missing()
                if tokens[cursor]!=expected:return result(kind,cursor,step)
                cursor+=1
        eligible=set(adj[stack[head]])-seen;cands=[]
        while not at_end() and tokens[cursor]!=tok.id('|'):
            x=tokens[cursor]
            if x not in eligible or x in cands:return result('candidate_mismatch',cursor,step)
            cands.append(x);cursor+=1
        if at_end():return missing()
        if set(cands)!=eligible:return result('candidate_mismatch',cursor,step)
        cursor+=1
        expected='FOUND' if stack[head]==dst else 'PUSH' if eligible else 'POP' if len(stack)>1 else 'EXHAUST'
        if at_end():return missing()
        if tokens[cursor]!=tok.id('<'+expected+'>'):return result('wrong_action',cursor,step)
        cursor+=1
        if expected=='PUSH':
            if at_end():return missing()
            if tokens[cursor]!=cands[0]:return result('push_not_first_candidate',cursor,step)
            cursor+=1
        if at_end():return missing()
        if tokens[cursor]!=tok.id(';'):return result('malformed_action',cursor,step)
        cursor+=1
        if expected=='PUSH':stack.append(cands[0]);seen.add(cands[0]);visited.append(cands[0])
        elif expected=='POP':stack.pop(head)
        else:terminal=expected
        step+=1
    if terminal is None:return end_error(len(tokens),step)
    if (terminal=='FOUND')!=(label==1):return result('terminal_inconsistent',len(tokens),step)
    return result()
