"""
Data preparation for multi-dataset ECAPA-TDNN training.

Loads TidyVoice, VoxPopuli, MLS and LibriSpeech
from HuggingFace Arrow format, extracts wav files,
and generates unified SpeechBrain CSV files.

Speaker IDs are prefixed by dataset name to avoid
collisions (e.g. tv_id010435, vp_1234).
"""

import csv
import io
import os

import numpy as np
import soundfile as sf
from tqdm import tqdm

from speechbrain.dataio.dataio import load_pkl, save_pkl
from speechbrain.utils.logger import get_logger

logger = get_logger(__name__)
OPT_FILE = "opt_multi_prepare.pkl"
TRAIN_CSV = "train.csv"
DEV_CSV = "dev.csv"
SAMPLERATE = 16000

DATASETS_TRAIN = [
    ("tidyvoice/train", "tv"),
    ("voxpopuli/train_fr", "vpfr"),
    ("voxpopuli/train_en", "vpen"),
    ("mls/train_dutch", "mlsnl"),
    ("mls/train_french", "mlsfr"),
    ("mls/train_german", "mlsde"),
    ("mls/train_italian", "mlsit"),
    ("mls/train_polish", "mlspl"),
    ("mls/train_portuguese", "mlspt"),
    ("mls/train_spanish", "mlses"),
    ("librispeech/train", "ls"),
]

SPLIT_RATIO = 90

SPK_COLUMNS = [
    "speaker_id", "client_id", "spk_id", "speaker",
]


def prepare_multi_dataset(
    data_folder,
    save_folder,
    work_folder=None,
    splits=["train", "dev"],
    seg_dur=3.0,
    skip_prep=False,
):
    if skip_prep:
        return

    if work_folder is None:
        work_folder = data_folder

    conf = {
        "data_folder": data_folder,
        "save_folder": save_folder,
        "work_folder": work_folder,
        "seg_dur": seg_dur,
        "version": 5,
    }

    os.makedirs(save_folder, exist_ok=True)

    if _skip(save_folder, conf):
        logger.info(
            "Skipping preparation, completed in previous run."
        )
        return

    from datasets import load_from_disk

    wav_dir = os.path.join(work_folder, "wav")
    os.makedirs(wav_dir, exist_ok=True)

    all_csv = os.path.join(save_folder, "all.csv")
    if not os.path.isfile(all_csv):
        _prepare_split(
            data_folder, DATASETS_TRAIN, wav_dir,
            all_csv, seg_dur, "train", load_from_disk,
        )
    else:
        logger.info(
            f"Extraction already done: {all_csv}"
        )

    train_csv = os.path.join(save_folder, TRAIN_CSV)
    dev_csv = os.path.join(save_folder, DEV_CSV)
    _split_by_utterance(
        all_csv, train_csv, dev_csv, SPLIT_RATIO
    )

    save_pkl(conf, os.path.join(save_folder, OPT_FILE))


def _skip(save_folder, conf):
    for f in [TRAIN_CSV, DEV_CSV]:
        if not os.path.isfile(
            os.path.join(save_folder, f)
        ):
            return False

    save_opt = os.path.join(save_folder, OPT_FILE)
    if os.path.isfile(save_opt):
        return load_pkl(save_opt) == conf
    return False


def _split_by_utterance(all_csv, train_csv, dev_csv,
                        train_pct):
    import random as rng
    rng.seed(1986)

    with open(all_csv, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    rng.shuffle(rows)
    split = int(len(rows) * train_pct / 100)
    train_rows = rows[:split]
    dev_rows = rows[split:]

    for path, data in [(train_csv, train_rows),
                       (dev_csv, dev_rows)]:
        with open(path, "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)

    spk_idx = header.index("spk_id")
    train_spk = set(r[spk_idx] for r in train_rows)
    dev_spk = set(r[spk_idx] for r in dev_rows)
    logger.info(
        f"Split {len(rows)} utterances: "
        f"{len(train_rows)} train "
        f"({len(train_spk)} spk), "
        f"{len(dev_rows)} dev "
        f"({len(dev_spk)} spk)"
    )


def _find_spk_col(columns):
    for c in SPK_COLUMNS:
        if c in columns:
            return c
    return None


def _prepare_split(
    data_folder, dataset_list, wav_dir,
    csv_file, seg_dur, split_name, load_fn,
):
    rows = [
        ["ID", "duration", "wav", "start", "stop",
         "spk_id"]
    ]
    total_kept = 0
    total_skipped = 0
    all_speakers = set()

    for subpath, prefix in dataset_list:
        ds_path = os.path.join(data_folder, subpath)
        if not os.path.isdir(ds_path):
            logger.warning(f"Not found, skipping: {ds_path}")
            continue

        logger.info(f"Loading {subpath}...")
        ds = load_fn(ds_path)

        if "audio" in ds.column_names:
            from datasets import Audio
            ds = ds.cast_column(
                "audio", Audio(decode=False)
            )

        spk_col = _find_spk_col(ds.column_names)
        if spk_col is None:
            logger.warning(
                f"No speaker column in {subpath}: "
                f"{ds.column_names}. Skipping."
            )
            continue

        kept = 0
        skipped = 0
        desc = f"{split_name}/{prefix}"

        for idx in tqdm(
            range(len(ds)), desc=desc, dynamic_ncols=True
        ):
            sample = ds[idx]
            raw_spk = str(sample[spk_col])
            spk_id = f"{prefix}_{raw_spk}"
            raw_audio = sample["audio"]
            array, sr = sf.read(
                io.BytesIO(raw_audio["bytes"])
            )
            array = array.astype(np.float32)

            if sr != SAMPLERATE:
                skipped += 1
                continue

            duration = len(array) / SAMPLERATE
            # +0.1s marge pour random_chunk (arrondi soundfile)
            if duration < seg_dur + 0.1:
                skipped += 1
                continue

            spk_dir = os.path.join(wav_dir, spk_id)
            os.makedirs(spk_dir, exist_ok=True)

            wav_name = f"{prefix}_{idx:07d}.wav"
            wav_path = os.path.join(spk_dir, wav_name)
            if not os.path.exists(wav_path):
                sf.write(wav_path, array, SAMPLERATE)

            audio_id = f"{spk_id}--{idx:07d}"
            rows.append([
                audio_id,
                str(duration),
                wav_path,
                0,
                len(array),
                spk_id,
            ])
            all_speakers.add(spk_id)
            kept += 1

        total_kept += kept
        total_skipped += skipped
        logger.info(
            f"  {prefix}: {kept} kept, "
            f"{skipped} skipped"
        )

    with open(
        csv_file, mode="w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(row)

    logger.info(
        f"{split_name}: {total_kept} samples, "
        f"{len(all_speakers)} speakers, "
        f"{total_skipped} skipped (< {seg_dur}s). "
        f"CSV: {csv_file}"
    )
