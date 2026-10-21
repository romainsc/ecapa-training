"""
Data preparation for multi-dataset ECAPA-TDNN training.

Loads TidyVoice, VoxPopuli, MLS and LibriSpeech
from HuggingFace Arrow format, extracts wav files,
and generates unified SpeechBrain CSV files.

Speaker IDs are prefixed by dataset name to avoid
collisions (e.g. tv_id010435, vp_1234).
"""

import csv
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

DATASETS_DEV = [
    ("tidyvoice/validate", "tv"),
]

SPK_COLUMNS = [
    "speaker_id", "client_id", "spk_id", "speaker",
]


def prepare_multi_dataset(
    data_folder,
    save_folder,
    splits=["train", "dev"],
    seg_dur=3.0,
    skip_prep=False,
):
    if skip_prep:
        return

    conf = {
        "data_folder": data_folder,
        "splits": splits,
        "save_folder": save_folder,
        "seg_dur": seg_dur,
        "version": 2,
    }

    os.makedirs(save_folder, exist_ok=True)

    if _skip(splits, save_folder, conf):
        logger.info(
            "Skipping preparation, completed in previous run."
        )
        return

    from datasets import load_from_disk

    wav_dir = os.path.join(save_folder, "wav")
    os.makedirs(wav_dir, exist_ok=True)

    if "train" in splits:
        csv_file = os.path.join(save_folder, TRAIN_CSV)
        _prepare_split(
            data_folder, DATASETS_TRAIN, wav_dir,
            csv_file, seg_dur, "train", load_from_disk,
        )

    if "dev" in splits:
        csv_file = os.path.join(save_folder, DEV_CSV)
        _prepare_split(
            data_folder, DATASETS_DEV, wav_dir,
            csv_file, seg_dur, "dev", load_from_disk,
        )

    save_pkl(conf, os.path.join(save_folder, OPT_FILE))


def _skip(splits, save_folder, conf):
    split_files = {"train": TRAIN_CSV, "dev": DEV_CSV}
    for split in splits:
        path = os.path.join(
            save_folder, split_files[split]
        )
        if not os.path.isfile(path):
            return False

    save_opt = os.path.join(save_folder, OPT_FILE)
    if os.path.isfile(save_opt):
        return load_pkl(save_opt) == conf
    return False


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
            audio = sample["audio"]
            array = np.array(
                audio["array"], dtype=np.float32
            )
            sr = audio["sampling_rate"]

            if sr != SAMPLERATE:
                skipped += 1
                continue

            duration = len(array) / SAMPLERATE
            if duration < seg_dur:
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
