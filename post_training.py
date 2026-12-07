#!/usr/bin/python3
"""Post-training: collect provenance and metrics.

Generates release/ with N1 (OSAID) artifacts.
Does NOT load the model or instantiate the YAML —
reads files as plain text to avoid !PLACEHOLDER
and GPU dependencies.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd):
    try:
        return subprocess.check_output(
            cmd, shell=True, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _dataset_provenance(data_folder):
    provenance = []
    data = Path(data_folder)
    if not data.exists():
        return provenance
    for entry in sorted(data.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        for sub in sorted(entry.iterdir()):
            if not sub.is_dir():
                continue
            info_path = sub / "dataset_info.json"
            info = {}
            if info_path.exists():
                with open(info_path) as f:
                    info = json.load(f)
            provenance.append({
                "dataset": entry.name,
                "split": sub.name,
                "num_examples": info.get(
                    "num_rows", "?"
                ),
                "features": list(
                    info.get("features", {}).keys()
                ),
            })
    return provenance


def _split_stats(save_folder):
    stats = {}
    for name in ["train.csv", "dev.csv", "all.csv"]:
        path = os.path.join(save_folder, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
        spk_idx = header.index("spk_id")
        speakers = set(r[spk_idx] for r in rows)
        stats[name] = {
            "utterances": len(rows),
            "speakers": len(speakers),
            "sha256": _hash_file(path),
        }
    return stats


def _parse_log(log_path):
    epochs = []
    if not os.path.exists(log_path):
        return epochs
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                epochs.append(line)
    return epochs


def main():
    if len(sys.argv) < 2:
        print("Usage: post_training.py <output_folder>"
              " [data_folder] [work_folder]")
        print("  output_folder: results/ecapa_*/1986")
        sys.exit(1)

    output = sys.argv[1]
    data_folder = sys.argv[2] if len(sys.argv) > 2 \
        else "/data"
    work_folder = sys.argv[3] if len(sys.argv) > 3 \
        else "/work"

    save_folder = os.path.join(output, "save")
    release_dir = os.path.join(output, "release")
    os.makedirs(release_dir, exist_ok=True)

    report = {
        "timestamp": time.strftime(
            "%Y-%m-%dT%H:%M:%S%z"
        ),
    }

    print("=== Hardware ===")
    report["gpu"] = _run(
        "nvidia-smi --query-gpu=name,memory.total"
        " --format=csv,noheader"
    )
    report["cpu"] = _run(
        "lscpu | grep 'Model name' | "
        "sed 's/.*: *//' | head -1"
    )
    report["ram"] = _run(
        "free -h | awk '/Mem:/{print $2}'"
    )
    print(f"  GPU: {report['gpu']}")
    print(f"  CPU: {report['cpu']}")
    print(f"  RAM: {report['ram']}")

    print("=== Git ===")
    report["git_commit"] = _run(
        "git -C /workspace rev-parse HEAD 2>/dev/null"
    )
    report["git_dirty"] = _run(
        "git -C /workspace status --porcelain "
        "2>/dev/null | wc -l"
    )
    print(f"  Commit: {report['git_commit']}")
    print(f"  Dirty files: {report['git_dirty']}")

    print("=== Dataset provenance ===")
    provenance = _dataset_provenance(data_folder)
    for p in provenance:
        print(f"  {p['dataset']}/{p['split']}: "
              f"{p['num_examples']} examples")
    report["datasets"] = provenance

    print("=== Split statistics ===")
    splits = _split_stats(save_folder)
    for name, s in splits.items():
        print(f"  {name}: {s['utterances']} utt, "
              f"{s['speakers']} spk")
    report["splits"] = splits

    print("=== Training metrics ===")
    log_path = os.path.join(output, "train_log.txt")
    epochs = _parse_log(log_path)
    report["metrics"] = epochs
    for line in epochs[-5:]:
        print(f"  {line}")

    print("=== Training precision ===")
    log_txt = os.path.join(output, "log.txt")
    precision = "unknown"
    if os.path.exists(log_txt):
        with open(log_txt) as f:
            for line in f:
                if "precision" in line.lower():
                    precision = line.strip()
                    break
    report["precision"] = precision
    print(f"  {precision}")

    report_path = os.path.join(
        release_dir, "provenance.json"
    )
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2,
                  ensure_ascii=False)
    print(f"\nReport: {report_path}")

    for src_name in ["Containerfile",
                     "requirements.txt"]:
        src = os.path.join("/workspace", src_name)
        if os.path.exists(src):
            shutil.copy2(
                src,
                os.path.join(release_dir, src_name),
            )

    env_log = os.path.join(output, "env.log")
    if os.path.exists(env_log):
        shutil.copy2(
            env_log,
            os.path.join(release_dir, "env.log"),
        )

    hparams = os.path.join(output, "hyperparams.yaml")
    if os.path.exists(hparams):
        shutil.copy2(
            hparams,
            os.path.join(release_dir,
                         "hyperparams.yaml"),
        )

    print("=== Post-training done ===")


if __name__ == "__main__":
    main()
