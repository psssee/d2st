"""Read-only check for this run. Only report final numbers after completion."""
import ast
import json
import math
import re
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    path = root / name
    return path.read_text(errors="replace") if path.is_file() else ""


def rows(log, kind):
    return [json.loads(line[line.index("{"):]) for line in log.splitlines()
            if '"_type": "' + kind + '"' in line]


def ordered(log, kind, total, passes):
    records = rows(log, kind)
    return ([r["iter"] for r in records] == [
        f"{i}/{total}" for i in range(200, total + 1, 200)] * passes
        and all(math.isfinite(v) for r in records for v in r.values()
                if isinstance(v, (int, float))))


def summary(train, test, console, checkpoint):
    sections = test.split("TEST with config:")[1:]
    checks = {
        "one_start": train.count("Start epoch:") == 1,
        "train": ordered(train, "train_iter", 30000, 1) and len(rows(train, "train_epoch")) == 1,
        "selection": ordered(train, "val_iter", 10000, 3) and len(rows(train, "val_epoch")) == 3,
        "tests": len(sections) == 2 and all(
            ordered(s, "val_iter", 10000, 1) and len(rows(s, "val_epoch")) == 1
            and s.count("not matched: []") == 2 and "checkpoint_best.pyth" in s
            for s in sections),
        "checkpoint": checkpoint,
        "finished": console.count("Finish running with config:") == 1,
        "finite": not re.search(r"\b(?:nan|inf|out of memory)\b", console, re.I),
    }
    report = dict(checks=checks, status="unresolved",
                  decoding_records=console.count("Error at decoding"),
                  tracebacks=console.count("Traceback (most recent call last)"))
    stats = [ast.literal_eval(line.split("Training pair curriculum ", 1)[1])
             for line in train.splitlines() if "Training pair curriculum " in line]
    counts = {s["tasks"]: s["hard"] for s in stats}
    report["curriculum"] = stats
    checks["schedule"] = all(counts.get(t) == n for t, n in
                             [(5000, 0), (15000, 2000), (30000, 6500)])
    checks["exit"] = read("exit_code.txt").strip() == "0"
    if all(checks.values()):
        acc = [round(rows(s, "val_epoch")[0]["top1_acc"], 3) for s in sections]
        delta = [round(x-y, 3) for x, y in zip(acc, [67.100, 82.304])]
        report.update(selection_pct=[round(r["top1_acc"], 3) for r in rows(train, "val_epoch")],
                      shots=[1, 5], test_pct=acc, baseline_019bfb2_pct=[67.100, 82.304],
                      delta_pp=delta, status="complete", review_errors=bool(report["tracebacks"]))
    return report


if __name__ == "__main__":
    ckpt = root / "checkpoints/checkpoint_best.pyth"
    print(json.dumps(summary(read("train.log"), read("test.log"), read("console.log"),
                             ckpt.is_file() and ckpt.stat().st_size > 0), indent=2))
