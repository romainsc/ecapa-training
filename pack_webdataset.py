#!/usr/bin/python3
"""Pack wav files into WebDataset tar shards.

Usage:
    python pack_webdataset.py <all.csv> <output_dir> \
        [--remap /work=/run/media/romain/NedisExt4/ecapa-work]
"""

import argparse
import csv
import io
import json
import os
import random
import sys
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("all_csv")
    parser.add_argument("output_dir")
    parser.add_argument(
        "--shard-size", type=int,
        # 1 Go per shard
        default=1_000_000_000,
    )
    parser.add_argument(
        "--remap",
        help="old=new path prefix replacement",
    )
    parser.add_argument(
        "--seed", type=int, default=1986,
    )
    args = parser.parse_args()

    remap_from, remap_to = None, None
    if args.remap and "=" in args.remap:
        remap_from, remap_to = (
            args.remap.split("=", 1)
        )

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.all_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    random.seed(args.seed)
    random.shuffle(rows)

    print(f"{len(rows)} samples to pack")

    shard_idx = 0
    shard_size = 0
    tar = None
    packed = 0
    skipped = 0
    shard_pattern = os.path.join(
        args.output_dir, "shard-%06d.tar"
    )

    def open_shard():
        nonlocal shard_idx, shard_size, tar
        if tar is not None:
            tar.close()
        path = shard_pattern % shard_idx
        tar = tarfile.open(path, "w")
        shard_size = 0
        shard_idx += 1

    open_shard()

    for i, row in enumerate(rows):
        if i % 10000 == 0:
            print(f"{i}/{len(rows)} ({100*i//len(rows)}%)"
                  f" shards={shard_idx} skipped={skipped}")

        wav_path = row["wav"]
        if remap_from:
            wav_path = wav_path.replace(
                remap_from, remap_to
            )

        if not os.path.exists(wav_path):
            skipped += 1
            continue

        key = row["ID"]
        spk_id = row["spk_id"]
        duration = row["duration"]

        wav_size = os.path.getsize(wav_path)

        with open(wav_path, "rb") as wf:
            wav_bytes = wf.read()

        wav_info = tarfile.TarInfo(name=f"{key}.wav")
        wav_info.size = len(wav_bytes)
        tar.addfile(wav_info, io.BytesIO(wav_bytes))

        meta = json.dumps({
            "spk_id": spk_id,
            "duration": float(duration),
        }).encode("utf-8")
        meta_info = tarfile.TarInfo(
            name=f"{key}.json"
        )
        meta_info.size = len(meta)
        tar.addfile(meta_info, io.BytesIO(meta))

        shard_size += wav_size
        packed += 1
        if shard_size >= args.shard_size:
            open_shard()

    if tar is not None:
        tar.close()

    print(f"Done: {packed} packed, {skipped} skipped, "
          f"{shard_idx} shards in {args.output_dir}")


if __name__ == "__main__":
    main()
