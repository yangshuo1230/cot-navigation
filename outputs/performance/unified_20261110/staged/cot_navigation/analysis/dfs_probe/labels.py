"""Position labels for natural DFS-state traces.

``h[t]`` is the residual after token ``t`` has been read. The next-token
target is ``token[t+1]``. Field identity is the field of token ``t``.

True search state follows the real graph and actions that were actually
eligible. Printed stack, visited and candidate tokens never update it.
A legal action is applied only after its closing semicolon has been read, so
every token of that record, including the semicolon, still carries the
pre-action state. An illegal action is committed at the first token that
makes it illegal; that token keeps the pre-action state, and later positions
are censored rather than treated as a new global state.
"""
from __future__ import annotations

STATE_FIELDS = ('frontier', 'visited', 'candidates', 'action')
FIELDS = STATE_FIELDS + ('separator',)
OPS = ('NONE', 'PUSH', 'POP', 'FOUND', 'EXHAUST')
STRATA = (
    'clean',
    'current_field_error_action_legal',
    'current_action_illegal',
    'prior_field_error_action_legal',
    'after_illegal',
    'after_terminal',
)


def _split_record(tokens, rec):
    """Four content groups, whether each group was closed, and the closer index."""
    separators = [(pos, 'bar') for pos in rec['bars']]
    if rec['semi'] is not None:
        separators.append((rec['semi'], 'semi'))
    contents, closed, closers = [], [], []
    cursor = rec['start']
    for pos, _kind in separators:
        contents.append([(i, tokens[i]) for i in range(cursor, pos)])
        closed.append(True)
        closers.append(pos)
        cursor = pos + 1
    if cursor < rec['end']:
        contents.append([(i, tokens[i]) for i in range(cursor, rec['end'])])
        closed.append(False)
        closers.append(None)
    while len(contents) < 4:
        contents.append([])
        closed.append(False)
        closers.append(None)
    return contents[:4], closed[:4], closers[:4]


def _nodes(pairs, inverse):
    """Local node ids, or None when any token is not a node of this graph."""
    out = []
    for _pos, token in pairs:
        if token not in inverse:
            return None
        out.append(inverse[token])
    return out


def _prefix_bad(kind, seq, expected):
    if seq is None:
        return True
    if kind == 'frontier':
        if len(seq) > len(expected):
            return True
        return any(seq[j] != expected[j] for j in range(len(seq)))
    seen = set()
    for node in seq:
        if node in seen or node not in expected:
            return True
        seen.add(node)
    return False


def _phase(pos, contents, closers, closed):
    out = {}
    for index, name in enumerate(STATE_FIELDS):
        group = contents[index]
        closer = closers[index]
        if group and group[0][0] <= pos <= group[-1][0]:
            out[name] = 'inside'
        elif closed[index] and closer is not None and pos >= closer:
            out[name] = 'after'
        else:
            out[name] = 'before'
    return out


def _members_before(final, appearances, pos):
    if final is None:
        return None
    return all(any(at < pos and node == item for at, node in appearances) for item in set(final))


def annotate(tokens, prompt_len, adj, source, target, tok, node_tokens):
    """Label every CoT position in ``tokens[prompt_len:]`` until YES/NO/STOP/EOS.

    ``adj`` and ``source``/``target`` use local node indices. ``node_tokens``
    maps those indices to vocabulary ids. Printed targets stay None when the
    field is unfinished or contains a token from outside the graph; empty
    printed stacks are a real empty set, not a repaired omission.
    """
    bar, semi = tok.id('|'), tok.id(';')
    halt = {tok.yes, tok.no, tok.id('<EOS>')}
    stop = tok.stoi.get('<STOP>')
    if stop is not None:
        halt.add(stop)
    op_of = {tok.id(f'<{name}>'): name for name in ('PUSH', 'POP', 'FOUND', 'EXHAUST')}
    inverse = {int(token): index for index, token in enumerate(node_tokens)}
    records, cursor = [], prompt_len
    while cursor < len(tokens) and tokens[cursor] not in halt:
        start = cursor
        bars = []
        while cursor < len(tokens) and tokens[cursor] != semi and tokens[cursor] not in halt:
            if tokens[cursor] == bar:
                bars.append(cursor)
            cursor += 1
        complete = cursor < len(tokens) and tokens[cursor] == semi
        semi_pos = cursor if complete else None
        end = cursor
        if complete:
            cursor += 1
        records.append({'start': start, 'end': end, 'bars': bars, 'semi': semi_pos,
                        'complete': complete, 'next': cursor})
        if not complete:
            break

    stack, visited, executed = [source], {source}, []
    marks, censored, prior_field = [], None, False

    def snapshot():
        top = stack[-1] if stack else None
        succ = None if top is None else set(adj[top])
        prev = executed[-1] if executed else ('NONE', -1)
        return {'order': tuple(stack), 'stack': set(stack), 'top': -1 if top is None else top,
                'visited': set(visited), 'succ': succ,
                'unsucc': None if succ is None else succ - visited,
                'eligible': None if succ is None else succ - visited,
                'prev_op': prev[0], 'prev_arg': prev[1]}

    for record_index, rec in enumerate(records):
        state = snapshot()
        contents, closed, closers = _split_record(tokens, rec)
        parsed = [_nodes(group, inverse) if (group or closed[i]) else [] for i, group in enumerate(contents)]
        # An unclosed field has no final printed target. A closed empty field does.
        final = []
        for index in range(4):
            if not closed[index] or parsed[index] is None:
                final.append(None)
            else:
                final.append(parsed[index])
        field_bad = False
        expected = (state['order'], state['visited'], state['eligible'] or set(), None)
        for index, kind in enumerate(('frontier', 'visited', 'candidates')):
            seq = parsed[index]
            if seq is None or (seq and _prefix_bad(kind, seq, expected[index])):
                field_bad = True
            elif closed[index]:
                if kind == 'frontier' and tuple(seq) != state['order']:
                    field_bad = True
                elif kind != 'frontier' and set(seq) != expected[index]:
                    field_bad = True
        action = _action(contents[3], inverse, op_of)
        commit, executable = _commit(action, state, rec, target)
        if action['extra'] is not None or (rec['complete'] and not executable and commit is None):
            # A finished record whose action still cannot be executed is illegal
            # at the semicolon. Incomplete prefixes are not guessed.
            if rec['complete'] and commit is None and not executable:
                commit = rec['semi']
        if censored is not None:
            stratum = 'after_illegal' if censored == 'illegal' else 'after_terminal'
        elif commit is not None:
            stratum = 'current_action_illegal'
        elif field_bad:
            stratum = 'current_field_error_action_legal'
        elif prior_field:
            stratum = 'prior_field_error_action_legal'
        else:
            stratum = 'clean'
        appearances = []
        for group, seq in zip(contents, parsed):
            if seq is None:
                appearances.append([])
            else:
                appearances.append([(pair[0], node) for pair, node in zip(group, seq)])
        prev_printed = ('NONE', -1) if record_index == 0 else records[record_index - 1].get('printed_action')
        located = {}
        for index, group in enumerate(contents):
            for offset, (pos, _token) in enumerate(group):
                located[pos] = (STATE_FIELDS[index], offset)
        span_end = rec['semi'] + 1 if rec['semi'] is not None else rec['end']
        for pos in range(rec['start'], span_end):
            token = tokens[pos]
            if pos in located:
                field, offset = located[pos]
            else:
                field, offset = 'separator', 0
            phase = _phase(pos, contents, closers, closed)
            true_defined = censored is None and (commit is None or pos <= commit)
            printed_stack = None if final[0] is None else set(final[0])
            printed_top = None if final[0] is None else (-1 if not final[0] else final[0][-1])
            printed_visited = None if final[1] is None else set(final[1])
            printed_candidates = None if final[2] is None else set(final[2])
            if printed_top is None or printed_top < 0:
                printed_succ = printed_unsucc = None
            else:
                printed_succ = set(adj[printed_top])
                printed_unsucc = None if printed_visited is None else printed_succ - printed_visited
            if prev_printed is None:
                printed_prev = (None, None)
            else:
                printed_prev = prev_printed
            marks.append({
                't': pos, 'token': int(token),
                # Distinguish the three identical bars by their grammatical
                # position. Only structurally complete four-boundary records
                # are eligible for the matched separator experiment.
                'separator_site': (rec['bars'].index(pos) if pos in rec['bars'] else 3)
                    if field == 'separator' and len(rec['bars']) == 3 and rec['complete'] else -1,
                'next_token': int(tokens[pos + 1]) if pos + 1 < len(tokens) else None,
                'field': field, 'record': record_index, 'index_in_field': offset,
                'phase': phase, 'stratum': stratum, 'field_error': field_bad,
                'true_defined': true_defined,
                'true_stack': set(state['stack']) if true_defined else None,
                'true_order': state['order'] if true_defined else None,
                'true_top': state['top'] if true_defined else None,
                'true_visited': set(state['visited']) if true_defined else None,
                'true_succ': set(state['succ']) if true_defined and state['succ'] is not None else None,
                'true_unsucc': set(state['unsucc']) if true_defined and state['unsucc'] is not None else None,
                'true_prev_op': state['prev_op'] if true_defined else None,
                'true_prev_arg': state['prev_arg'] if true_defined else None,
                'printed_stack': printed_stack, 'printed_top': printed_top,
                'printed_visited': printed_visited, 'printed_candidates': printed_candidates,
                'printed_succ': printed_succ, 'printed_unsucc': printed_unsucc,
                'printed_prev_op': printed_prev[0], 'printed_prev_arg': printed_prev[1],
                'printed_order': tuple(final[0]) if final[0] is not None else None,
                'closed_before': tuple(bool(closed[k] and closers[k] is not None and closers[k] < pos)
                                       for k in range(4)),
                'members_before': tuple(_members_before(final[k], appearances[k], pos) for k in range(4)),
                'input_node': inverse.get(int(token), -1),
            })
        rec['printed_action'] = _printed_action(action, rec)
        if censored is not None:
            continue
        if commit is not None:
            # The illegal token itself kept the pre-action state. Later records
            # are not a continuation of that state.
            censored = 'illegal'
            continue
        if executable and rec['complete']:
            # The semicolon has been read, so positions after this record see
            # the updated machine. Printed field errors do not block that.
            _execute(stack, visited, executed, action)
            if action['op'] in ('FOUND', 'EXHAUST'):
                censored = 'terminal'
            if field_bad:
                prior_field = True
        elif field_bad and rec['complete']:
            prior_field = True
    return {'positions': marks, 'records': len(records), 'censored': censored,
            'tail': cursor, 'prompt_len': prompt_len}


def _action(pairs, inverse, op_of):
    info = {'op': None, 'arg': None, 'op_pos': None, 'arg_pos': None, 'extra': None, 'pairs': pairs}
    if not pairs:
        return info
    info['op_pos'] = pairs[0][0]
    info['op'] = op_of.get(pairs[0][1])
    if info['op'] == 'PUSH' and len(pairs) >= 2:
        info['arg_pos'] = pairs[1][0]
        info['arg'] = inverse.get(pairs[1][1])
        if len(pairs) > 2:
            info['extra'] = pairs[2][0]
    elif info['op'] in ('POP', 'FOUND', 'EXHAUST') and len(pairs) > 1:
        info['extra'] = pairs[1][0]
    elif info['op'] is None and len(pairs) > 1:
        info['extra'] = pairs[1][0]
    return info


def _printed_action(action, rec):
    """Previous-record label: a determined printed operator, else missing."""
    if action['op'] is None:
        return None
    if action['extra'] is not None:
        return None
    if action['op'] == 'PUSH':
        if action['arg'] is None:
            return None
        return ('PUSH', action['arg'])
    if not rec['complete'] and action['op_pos'] is None:
        return None
    return (action['op'], -1)


def _wanted(state, target):
    if state['top'] < 0:
        return None
    if state['top'] == target:
        return 'FOUND'
    if state['eligible']:
        return 'PUSH'
    if len(state['order']) > 1:
        return 'POP'
    return 'EXHAUST'


def _commit(action, state, rec, target):
    """Return ``(commit_pos or None, executable)``.

    ``commit_pos`` is the token that makes the action illegal. The machine
    does not advance on a merely complete legal action; the caller waits for
    the semicolon. ``executable`` means the action tokens are a graph-legal
    operator and argument, with no extra tokens.
    """
    wanted = _wanted(state, target)
    op, arg = action['op'], action['arg']
    if action['extra'] is not None:
        return action['extra'], False
    if op is None:
        return None, False
    if op != wanted:
        return action['op_pos'], False
    if op == 'PUSH':
        if action['arg_pos'] is None:
            return None, False
        if arg not in (state['eligible'] or set()):
            return action['arg_pos'], False
        return None, True
    return None, True


def _execute(stack, visited, executed, action):
    if action['op'] == 'PUSH':
        stack.append(action['arg'])
        visited.add(action['arg'])
        executed.append(('PUSH', action['arg']))
    elif action['op'] == 'POP':
        stack.pop()
        executed.append(('POP', -1))
    else:
        executed.append((action['op'], -1))
