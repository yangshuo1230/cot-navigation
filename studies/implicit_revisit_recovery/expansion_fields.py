"""Audit complete candidate fields by their position in a DFS execution."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from full_trace import audit as full_trace_audit
from run import replay, run

SCOPES = ("root", "first", "first_before_pop", "first_after_pop", "pop_revisit")


def audit(trace, pred, adj, src, dst, tok, *, label):
    counts = Counter(n=1)
    seen = set()
    has_popped = previous_pop = False
    pop = tok.id("<POP>")

    def observe(record, current, expected, printed, closed, action,
                complete, cancel, legal, priority, errors):
        nonlocal has_popped, previous_pop
        if not cancel:
            scopes = []
            if not seen:
                scopes.append("root")
            if current not in seen:
                scopes += ["first", "first_after_pop" if has_popped else "first_before_pop"]
            elif previous_pop:
                scopes.append("pop_revisit")
            seen.add(current)
            good = closed and len(printed) == len(expected) and set(printed) == expected
            for scope in scopes:
                counts[f"{scope}_records"] += 1
                counts[f"{scope}_closed"] += int(closed)
                counts[f"{scope}_correct"] += int(good)
                counts[f"{scope}_correct_action"] += int(complete and legal and priority)
        previous_pop = complete and legal and action == [pop]
        has_popped |= previous_pop

    replay(trace, pred, adj, src, dst, tok, label=label, observe_record=observe)
    repair = full_trace_audit(trace, pred, adj, src, dst, tok, label=label)
    counts.update(repair)
    counts["n"] = 1
    counts["answer_correct_with_repair"] = int(pred == label and bool(repair["with_repair"]))
    counts["answer_correct_with_legal_repair"] = int(pred == label and bool(repair["repaired_and_legal"]))
    return counts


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
        "# Candidate accuracy at first expansion and after backtracking", "",
        "All rates use records reached by graph-executable actions. An unclosed candidate field counts as incorrect.",
        "First includes the root. First before POP includes the root and the initial descent.",
        "Rates after the root condition on the states each model reaches in its own free rollout.",
        "A correct action follows the DFS oracle and the printed candidate priority.",
        "Label 1 is reachable. Label 0 is unreachable.", "",
        "|Depth|Arm|Task|Label|Scope|Candidate correct / reached|Closed / reached|Action correct / reached|",
        "|---:|---|---|---|---|---:|---:|---:|",
    ]
    for k, c in sorted(groups.items()):
        for s in SCOPES:
            n = c[f"{s}_records"]
            lines.append("| " + " | ".join(map(str, (
                *k, s, rate(c[f"{s}_correct"], n), rate(c[f"{s}_closed"], n),
                rate(c[f"{s}_correct_action"], n),
            ))) + " |")
    lines += [
        "", "## Repairs and final answers", "",
        "Answer correctness is descriptive within the repaired subset. It does not measure the counterfactual effect of a repair.",
        "", "|Depth|Arm|Task|Label|Any repair / all|Correct answers among repaired|Correct answer and repaired / all|Correct answer and repair-aware legal / all|",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for k, c in sorted(groups.items()):
        n, r = c["n"], c["with_repair"]
        lines.append("| " + " | ".join(map(str, (
            *k, rate(r, n), rate(c["answer_correct_with_repair"], r),
            rate(c["answer_correct_with_repair"], n),
            rate(c["answer_correct_with_legal_repair"], n),
        ))) + " |")
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(out / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["main", "hard", "n32", "n64", "deep"])
    run(parser.parse_args(), audit=audit, report=summarize,
        audit_schema="implicit_expansion_fields_v1", audit_source=Path(__file__).resolve())
