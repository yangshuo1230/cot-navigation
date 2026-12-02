"""Measure full DFS trace legality while allowing multiple implicit repairs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from run import replay, run


def audit(trace, pred, adj, src, dst, tok, *, label):
    pending = {}
    repairs = 0
    invalid_action = False
    invalid_record = False
    suffix_error = False
    previous_pop = False
    push, pop = tok.id("<PUSH>"), tok.id("<POP>")

    def observe(record, current, expected, printed, closed, action,
                complete, cancel, legal, priority, errors):
        nonlocal repairs, invalid_action, invalid_record, suffix_error, previous_pop
        if repairs and (errors or cancel or not complete):
            suffix_error = True
        if any(e["field"] == "action" for e in errors) or (complete and not cancel and (not legal or not priority)):
            invalid_action = True
        if cancel or not complete:
            invalid_record = True
        elif errors:
            repairable = (
                legal and priority and closed and action[0] == push
                and printed.count(action[1]) == 1
                and all(e["field"] == "candidate" for e in errors)
                and all(tok.node_lo <= v < tok.node_lo + tok.n_node_tokens for v in printed)
            )
            if repairable:
                count, missing = pending.get(current, (0, set()))
                pending[current] = count + 1, missing | (expected - set(printed))
            else:
                invalid_record = True
        elif current in pending and previous_pop:
            count, missing = pending[current]
            if missing <= expected:
                del pending[current]
                repairs += 1
                result["resolved_error_records"] += count
        previous_pop = complete and legal and action == [pop]

    result = Counter(n=1)
    detail = replay(trace, pred, adj, src, dst, tok, label=label, observe_record=observe)
    complete = detail["execution_complete"]
    full_valid = complete and not invalid_record and not invalid_action and not pending
    result.update(strict_legal=int(detail["literal_valid"]), repair_aware_legal=int(full_valid),
                  action_error=int(invalid_action), unresolved=int(bool(pending)),
                  execution_incomplete=int(not complete))
    if repairs:
        key = str(repairs)
        result.update(with_repair=1, repaired_and_legal=int(full_valid),
                      suffix_clean_to_terminal=int(complete and not suffix_error),
                      repaired_incomplete=int(not complete))
        result[f"repairs_{key}"] += 1
        result[f"legal_repairs_{key}"] += int(full_valid)
    return result


def summarize(outputs, out):
    groups = defaultdict(Counter)
    for result in outputs:
        p = result["provenance"]
        for label, counts in result["by_label"].items():
            for split in ("all", str(label)):
                groups[p["depth"], p["group"], p["task"], split].update(counts)

    def rate(x, n):
        return f"{x}/{n} ({x/n:.2%})" if n else f"{x}/{n} (N/A)"

    lines = [
        "# Full CoT legality with multiple implicit DFS repairs", "",
        "The full trace must execute legal DFS actions and reach FOUND or EXHAUST.",
        "Only candidate-field errors preserving a legal PUSH can be repaired. A clean later POP-return",
        "to that node must show all originally omitted candidates still eligible and correctly listed.",
        "Several wrong records can be resolved at one return; the histogram counts successful return records.",
        "Strict suffix counts fully clean execution from the first successful return through termination.",
        "Label 1 is reachable. Label 0 is unreachable. Counts pool seeds for each depth/arm/task.", "",
        "|Depth|Arm|Task|Label|Strict legal / all|Repair-aware legal / all|Full legal among repaired|Strict suffix among repaired|Incomplete among repaired|Any action error|Repair count (legal / total)|",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for (depth, group, task, split), c in sorted(groups.items()):
        n, r = c["n"], c["with_repair"]
        histogram = ", ".join(
            f"{k}: {c[f'legal_repairs_{k}']}/{c[f'repairs_{k}']}"
            for k in sorted(int(k.removeprefix("repairs_")) for k in c if k.startswith("repairs_"))
        )
        fields = (depth, group, task, split, rate(c["strict_legal"], n),
                  rate(c["repair_aware_legal"], n), rate(c["repaired_and_legal"], r),
                  rate(c["suffix_clean_to_terminal"], r), rate(c["repaired_incomplete"], r),
                  rate(c["action_error"], n), histogram)
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(out / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["n32", "n64", "main", "deep", "hard"])
    run(parser.parse_args(), audit=audit, report=summarize,
        audit_schema="implicit_revisit_full_trace_v1", audit_source=Path(__file__).resolve())
