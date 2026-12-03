"""FIFO expansion records: head | new children ; (the goal has no children)."""
from collections import deque


def node_error(tokens,label,adj,src,dst,tok,budget=False):
    """FIFO groups permit every sibling order and localize the first invalid node."""
    groups,seen=deque([{src}]),{src}
    for i,v in enumerate(tokens):
        if v==tok.stoi.get('<STOP>'):return 'budget_termination',i,i
        if i and tokens[i-1]==dst:return 'goal_stop_error',i,i
        if not groups:return 'continued_after_exhaustion',i,i
        if v not in groups[0]:return 'wrong_start' if not i else 'wrong_queue_head',i,i
        groups[0].remove(v)
        if not groups[0]:groups.popleft()
        pending=set(adj.get(v,()))-seen
        if pending:groups.append(pending);seen.update(pending)
    found=bool(tokens and tokens[-1]==dst)
    if (found and label==1) or (not found and not groups and label==0):return None,None,None
    return 'budget_termination' if budget else 'early_stop',len(tokens),len(tokens)


def expansion_body(steps, nodes, tok):
    body = []
    begin = True
    for step in steps:
        if begin:
            body.extend((nodes[step.cur], tok.id('|')))
        begin = step.action != 'PUSH'
        if begin:
            body.append(tok.id(';'))
        else:
            body.append(nodes[step.arg])
    return body


def expansion_error(tokens, label, adj, src, dst, tok, budget=False):
    queue, seen = deque([src]), {src}
    pos = record = 0
    def missing():
        return ('budget_termination' if budget else 'early_stop', pos, record)
    def ended():
        return pos >= len(tokens) or tokens[pos] == tok.stoi.get('<STOP>')
    while queue:
        head = queue.popleft()
        if ended():return missing()
        if tokens[pos] != head:return ('wrong_queue_head' if record else 'wrong_start', pos, record)
        pos += 1
        if ended():return missing()
        if tokens[pos] != tok.id('|'):return ('malformed_record', pos, record)
        pos += 1
        eligible = set() if head == dst else set(adj.get(head, ())) - seen
        while not ended() and tokens[pos] != tok.id(';'):
            child = tokens[pos]
            if head == dst:return ('goal_stop_error', pos, record)
            if child in seen:return ('repeated_node', pos, record)
            if child not in eligible:return ('non_edge', pos, record)
            eligible.remove(child);seen.add(child);queue.append(child)
            pos += 1
        if ended():return missing()
        if eligible:return ('skipped_child', pos, record)
        pos += 1
        record += 1
        if head == dst or not queue:
            if pos != len(tokens):return ('goal_stop_error' if head == dst else 'continued_after_exhaustion',pos,record)
            if (head == dst) != bool(label):return ('terminal_inconsistent',pos,record)
            return None,None,None
