"""Directed errors and paired inference ablations on the same episodes."""
import csv
from collections import Counter
from pathlib import Path


class StateDiagnostics:
    def __init__(self):
        self.rows = []

    def add(self, index, task, outputs):
        classes = task["batch_class_list"].long()
        labels = task["target_labels"].long()
        truth = task["real_target_labels"].long().tolist()
        if classes[labels].tolist() != truth:
            raise ValueError("Local labels disagree with episode class mapping")
        predictions = [
            classes[outputs[k].topk(1, dim=1).indices.flatten()].tolist()
            for k in ("logits", "off_logits", "tail_logits")
        ]
        options = tuple(classes.tolist())
        for actual, mid, off, tail in zip(truth, *predictions):
            self.rows.append((index, actual, mid, off, tail, options))

    def save(self, output, shot):
        path = Path(output)
        with (path / f"predictions.{shot}shot.tsv").open("x", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["episode", "truth", "mid", "off", "tail", "classes"])
            for *values, options in self.rows:
                writer.writerow([*values, ",".join(map(str, options))])
        for limit in (2000, None):
            counts, opportunities = Counter(), Counter()
            for index, actual, mid, off, tail, options in self.rows:
                if limit and index >= limit:
                    continue
                for alternative in options:
                    if alternative != actual:
                        opportunities[actual, alternative] += 1
                for mode, pred in enumerate((mid, off, tail)):
                    counts[actual, pred, mode] += 1
            suffix = "first2000" if limit else "all"
            with (path / f"confusion.{shot}shot.{suffix}.tsv").open("x", newline="") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(["truth", "alternative", "opportunities",
                                 "mid_errors", "off_errors", "tail_errors"])
                for (a, b), n in sorted(opportunities.items()):
                    writer.writerow([a, b, n, *(counts[a, b, i] for i in range(3))])
