"""
Step 4 — Build train/val/test splits and generate dataset statistics.

Splitting strategy:
  - Groups are formed by source_id, not individual pairs, to prevent data
    leakage (all paraphrase variants of the same source paragraph stay in
    the same split).
  - 80% train / 10% val / 10% test per domain.

Outputs:
  data/filtered/train.jsonl
  data/filtered/val.jsonl
  data/filtered/test.jsonl
  data/filtered/spot_check_sample.jsonl
  data/filtered/stats_report.json

Run:
    cd paraphrase-generation
    python data/synthetic_pipeline/step4_build_splits.py
"""
import json
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

FIL_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "filtered")
RAW_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")
GEN_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")


def count_records(filepath: str) -> int:
    if not os.path.exists(filepath):
        return 0
    with open(filepath, 'r', encoding='utf-8') as f:
        return sum(1 for _ in f)


def get_stats():
    stats = {
        "source_paragraphs_collected": {d: 0 for d in ["general", "legal", "medical"]},
        "pairs_generated": {d: 0 for d in ["general", "legal", "medical"]},
        "pairs_kept": {d: 0 for d in ["general", "legal", "medical"]},
        "pairs_rejected": {d: 0 for d in ["general", "legal", "medical"]},
        "rejection_reasons": defaultdict(int),
        "metrics_mean": {},
        "metrics_median": {},
        "metrics_std": {},
        "overall_keep_rate": 0.0,
        "splits": {},
    }

    for domain in stats["source_paragraphs_collected"]:
        stats["source_paragraphs_collected"][domain] = count_records(
            os.path.join(RAW_DATA_DIR, f"{domain}.jsonl")
        )
        stats["pairs_generated"][domain] = count_records(
            os.path.join(GEN_DATA_DIR, f"{domain}_checkpoint.jsonl")
        )

    accepted_path = os.path.join(FIL_DATA_DIR, "paraphrase_dataset.jsonl")
    rejected_path = os.path.join(FIL_DATA_DIR, "paraphrase_dataset_REJECTED.jsonl")

    kept_records = []
    if os.path.exists(accepted_path):
        with open(accepted_path, 'r', encoding='utf-8') as f:
            for line in f:
                rec = json.loads(line)
                stats["pairs_kept"][rec["domain"]] += 1
                kept_records.append(rec)

    if os.path.exists(rejected_path):
        with open(rejected_path, 'r', encoding='utf-8') as f:
            for line in f:
                rec = json.loads(line)
                stats["pairs_rejected"][rec["domain"]] += 1
                for reason in rec.get("rejection_reasons", []):
                    stats["rejection_reasons"][reason] += 1

    total_generated = sum(stats["pairs_generated"].values())
    total_kept = sum(stats["pairs_kept"].values())
    stats["overall_keep_rate"] = total_kept / max(total_generated, 1)

    metrics_lists = defaultdict(list)
    for r in kept_records:
        metrics_lists["length_ratio"].append(r["length_ratio"])
        metrics_lists["semantic_similarity"].append(r["semantic_similarity"])
        metrics_lists["lexical_overlap"].append(r["lexical_overlap"])
        metrics_lists["self_bleu"].append(r["self_bleu"])

    for k, vlist in metrics_lists.items():
        if len(vlist) > 1:
            stats["metrics_mean"][k] = round(statistics.mean(vlist), 3)
            stats["metrics_median"][k] = round(statistics.median(vlist), 3)
            stats["metrics_std"][k] = round(statistics.stdev(vlist), 3)

    return stats, kept_records


def build_splits_and_reports():
    stats, kept_records = get_stats()

    # Group by source_id to prevent leakage
    groups_by_domain = defaultdict(lambda: defaultdict(list))
    for r in kept_records:
        groups_by_domain[r["domain"]][r["source_id"]].append(r)

    train_records, val_records, test_records, spot_check = [], [], [], []

    for domain, source_groups in groups_by_domain.items():
        source_ids = list(source_groups.keys())
        random.seed(42)
        random.shuffle(source_ids)

        n = len(source_ids)
        train_n = int(n * 0.8)
        val_n = int(n * 0.1)

        train_ids = source_ids[:train_n]
        val_ids = source_ids[train_n:train_n + val_n]
        test_ids = source_ids[train_n + val_n:]
        spot_ids = random.sample(source_ids, min(10, n))

        for sid in train_ids:
            train_records.extend(source_groups[sid])
        for sid in val_ids:
            val_records.extend(source_groups[sid])
        for sid in test_ids:
            test_records.extend(source_groups[sid])
        for sid in spot_ids:
            spot_check.extend(source_groups[sid][:1])

        stats["splits"][domain] = {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        }

    os.makedirs(FIL_DATA_DIR, exist_ok=True)

    def write_split(records, name):
        path = os.path.join(FIL_DATA_DIR, f"{name}.jsonl")
        with open(path, 'w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps({
                    "source_text": r["source_text"],
                    "paraphrase_text": r["paraphrase_text"],
                    "domain": r["domain"],
                    "pair_id": r["pair_id"],
                }) + "\n")

    write_split(train_records, "train")
    write_split(val_records, "val")
    write_split(test_records, "test")
    write_split(spot_check, "spot_check_sample")

    stats_path = os.path.join(FIL_DATA_DIR, "stats_report.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    print(f"Splits written:")
    print(f"  train: {len(train_records)} pairs")
    print(f"  val:   {len(val_records)} pairs")
    print(f"  test:  {len(test_records)} pairs")
    print(f"Overall keep rate: {stats['overall_keep_rate'] * 100:.1f}%")
    print(f"Stats report: {stats_path}")


if __name__ == "__main__":
    build_splits_and_reports()
