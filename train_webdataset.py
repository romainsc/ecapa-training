#!/usr/bin/python3
"""ECAPA-TDNN training with WebDataset for HDD.

Uses tar shards for sequential reads instead of
random wav file access. Falls back to CSV-based
training if no shards are found.

Usage:
    python train_webdataset.py hparams/train.yaml \
        --data_folder=/data --work_folder=/work \
        --device=cuda
"""

import csv
import glob
import io
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
import webdataset as wds
from hyperpyyaml import load_hyperpyyaml

import speechbrain as sb
from speechbrain.dataio import audio_io
from speechbrain.utils.distributed import run_on_main


class SpeakerBrain(sb.core.Brain):

    def compute_forward(self, batch, stage):
        batch = batch.to(self.device)
        wavs, lens = batch.sig

        if stage == sb.Stage.TRAIN and hasattr(
            self.hparams, "wav_augment"
        ):
            wavs, lens = self.hparams.wav_augment(
                wavs, lens
            )

        if (
            hasattr(self.hparams, "use_tacotron2_mel_spec")
            and self.hparams.use_tacotron2_mel_spec
        ):
            feats = self.hparams.compute_features(
                audio=wavs
            )
            feats = torch.transpose(feats, 1, 2)
        else:
            feats = self.modules.compute_features(wavs)
        feats = self.modules.mean_var_norm(feats, lens)

        embeddings = self.modules.embedding_model(feats)
        outputs = self.modules.classifier(embeddings)

        return outputs, lens

    def compute_objectives(self, predictions, batch,
                           stage):
        predictions, lens = predictions
        uttid = batch.id
        spkid, _ = batch.spk_id_encoded

        if stage == sb.Stage.TRAIN and hasattr(
            self.hparams, "wav_augment"
        ):
            spkid = (
                self.hparams.wav_augment.replicate_labels(
                    spkid
                )
            )

        loss = self.hparams.compute_cost(
            predictions, spkid, lens
        )

        if stage == sb.Stage.TRAIN and hasattr(
            self.hparams.lr_annealing, "on_batch_end"
        ):
            self.hparams.lr_annealing.on_batch_end(
                self.optimizer
            )

        if stage != sb.Stage.TRAIN:
            self.error_metrics.append(
                uttid, predictions, spkid, lens
            )

        return loss

    def on_stage_start(self, stage, epoch=None):
        if stage != sb.Stage.TRAIN:
            self.error_metrics = (
                self.hparams.error_stats()
            )

    def on_stage_end(self, stage, stage_loss,
                     epoch=None):
        stage_stats = {"loss": stage_loss}
        if stage == sb.Stage.TRAIN:
            self.train_stats = stage_stats
        else:
            stage_stats["ErrorRate"] = (
                self.error_metrics.summarize("average")
            )

        if stage == sb.Stage.VALID:
            old_lr, new_lr = (
                self.hparams.lr_annealing(epoch)
            )
            sb.nnet.schedulers.update_learning_rate(
                self.optimizer, new_lr
            )

            self.hparams.train_logger.log_stats(
                stats_meta={
                    "epoch": epoch, "lr": old_lr
                },
                train_stats=self.train_stats,
                valid_stats=stage_stats,
            )
            self.checkpointer.save_and_keep_only(
                meta={
                    "ErrorRate": stage_stats["ErrorRate"]
                },
                min_keys=["ErrorRate"],
            )


def _build_label_encoder(hparams):
    all_csv = os.path.join(
        hparams["save_folder"], "all.csv"
    )
    label_encoder = sb.dataio.encoder.CategoricalEncoder()
    lab_enc_file = os.path.join(
        hparams["save_folder"], "label_encoder.txt"
    )

    if os.path.exists(lab_enc_file):
        label_encoder.load(lab_enc_file)
    else:
        with open(all_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            spk_ids = sorted(
                set(row["spk_id"] for row in reader)
            )
        for spk in spk_ids:
            label_encoder.ensure_label(spk)
        label_encoder.save(lab_enc_file)

    return label_encoder


def _decode_sample(sample, snt_len_sample,
                   sample_rate, label_encoder):
    wav_bytes = sample["wav"]
    meta = json.loads(sample["json"].decode("utf-8"))

    array, sr = sf.read(io.BytesIO(wav_bytes))
    array = array.astype(np.float32)

    n_samples = len(array)
    if n_samples > snt_len_sample:
        start = random.randint(
            0, n_samples - snt_len_sample
        )
        array = array[start:start + snt_len_sample]
    elif n_samples < snt_len_sample:
        array = np.pad(
            array, (0, snt_len_sample - n_samples)
        )

    sig = torch.from_numpy(array)
    spk_id = meta["spk_id"]
    spk_encoded = label_encoder.encode_sequence_torch(
        [spk_id]
    )

    return {
        "__key__": sample["__key__"],
        "sig": sig,
        "spk_id_encoded": spk_encoded,
        "id": sample["__key__"],
    }


class _WdsBatch:
    """Batch compatible with SpeakerBrain (same
    interface as PaddedBatch)."""

    def __init__(self, ids, sig, sig_lens,
                 spk_encoded, spk_lens):
        self.id = ids
        self.sig = sb.dataio.batch.PaddedData(
            sig, sig_lens
        )
        self.spk_id_encoded = sb.dataio.batch.PaddedData(
            spk_encoded, spk_lens
        )

    def to(self, device):
        self.sig = sb.dataio.batch.PaddedData(
            self.sig.data.to(device),
            self.sig.lengths.to(device),
        )
        self.spk_id_encoded = sb.dataio.batch.PaddedData(
            self.spk_id_encoded.data.to(device),
            self.spk_id_encoded.lengths.to(device),
        )
        return self


def _collate_fn(batch):
    sigs = [b["sig"] for b in batch]
    max_len = max(s.shape[0] for s in sigs)
    padded = torch.zeros(len(sigs), max_len)
    lens = torch.zeros(len(sigs))
    for i, s in enumerate(sigs):
        padded[i, :s.shape[0]] = s
        lens[i] = s.shape[0] / max_len

    spk_encoded = torch.stack(
        [b["spk_id_encoded"] for b in batch]
    )
    ids = [b["id"] for b in batch]

    return _WdsBatch(
        ids, padded, lens,
        spk_encoded, torch.ones(len(batch)),
    )


def make_webdataset_loader(hparams, label_encoder):
    wds_dir = hparams["webdataset_dir"]
    urls = sorted(glob.glob(
        os.path.join(wds_dir, "shard-*.tar")
    ))
    print(f"WebDataset: {len(urls)} shards in {wds_dir}")

    snt_len_sample = int(
        hparams["sample_rate"] * hparams["sentence_len"]
    )
    sr = hparams["sample_rate"]

    dataset = (
        wds.WebDataset(urls, shardshuffle=len(urls))
        # 10000 samples in shuffle buffer
        .shuffle(10000)
        .map(lambda s: _decode_sample(
            s, snt_len_sample, sr, label_encoder
        ))
    )

    loader = wds.WebLoader(
        dataset,
        batch_size=hparams["batch_size"],
        num_workers=hparams["num_workers"],
        collate_fn=_collate_fn,
    )

    return loader


def dataio_prep_valid(hparams, label_encoder):
    data_folder = hparams["data_folder"]

    valid_data = (
        sb.dataio.dataset.DynamicItemDataset.from_csv(
            csv_path=hparams["valid_annotation"],
            replacements={"data_root": data_folder},
        )
    )

    snt_len_sample = int(
        hparams["sample_rate"] * hparams["sentence_len"]
    )

    @sb.utils.data_pipeline.takes(
        "wav", "start", "stop", "duration"
    )
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline(wav, start, stop, duration):
        if hparams["random_chunk"]:
            duration_sample = int(
                duration * hparams["sample_rate"]
            )
            start = random.randint(
                0, duration_sample - snt_len_sample
            )
            stop = start + snt_len_sample
        else:
            start = int(start)
            stop = int(stop)
        num_frames = stop - start
        sig, fs = audio_io.load(
            wav, num_frames=num_frames,
            frame_offset=start,
        )
        sig = sig.transpose(0, 1).squeeze(1)
        return sig

    sb.dataio.dataset.add_dynamic_item(
        [valid_data], audio_pipeline
    )

    @sb.utils.data_pipeline.takes("spk_id")
    @sb.utils.data_pipeline.provides(
        "spk_id", "spk_id_encoded"
    )
    def label_pipeline(spk_id):
        yield spk_id
        spk_id_encoded = (
            label_encoder.encode_sequence_torch(
                [spk_id]
            )
        )
        yield spk_id_encoded

    sb.dataio.dataset.add_dynamic_item(
        [valid_data], label_pipeline
    )

    sb.dataio.dataset.set_output_keys(
        [valid_data],
        ["id", "sig", "spk_id_encoded"],
    )

    return valid_data


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True

    hparams_file, run_opts, overrides = (
        sb.parse_arguments(sys.argv[1:])
    )

    sb.utils.distributed.ddp_init_group(run_opts)

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    from multi_dataset_prepare import (
        prepare_multi_dataset,
    )

    run_on_main(
        prepare_multi_dataset,
        kwargs={
            "data_folder": hparams["data_folder"],
            "save_folder": hparams["save_folder"],
            "work_folder": hparams["work_folder"],
            "splits": ["train", "dev"],
            "seg_dur": hparams["sentence_len"],
            "skip_prep": hparams["skip_prep"],
        },
    )
    sb.utils.distributed.run_on_main(
        hparams["prepare_noise_data"]
    )
    sb.utils.distributed.run_on_main(
        hparams["prepare_rir_data"]
    )

    wds_dir = hparams.get("webdataset_dir", "")
    use_wds = (
        wds_dir
        and os.path.isdir(wds_dir)
        and glob.glob(os.path.join(wds_dir, "*.tar"))
    )

    label_encoder = _build_label_encoder(hparams)

    if use_wds:
        print("Using WebDataset (sequential reads)")
        train_loader = make_webdataset_loader(
            hparams, label_encoder
        )
        valid_data = dataio_prep_valid(
            hparams, label_encoder
        )
    else:
        print("WebDataset not found, using CSV")
        from train import dataio_prep
        _, valid_data, label_encoder = dataio_prep(
            hparams
        )
        train_loader = None

    sb.core.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    speaker_brain = SpeakerBrain(
        modules=hparams["modules"],
        opt_class=hparams["opt_class"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )

    if use_wds:
        speaker_brain.fit(
            speaker_brain.hparams.epoch_counter,
            train_loader,
            valid_data,
            train_loader_kwargs={},
            valid_loader_kwargs=(
                hparams["dataloader_options"]
            ),
        )
    else:
        from train import dataio_prep
        train_data, valid_data, _ = dataio_prep(hparams)
        speaker_brain.fit(
            speaker_brain.hparams.epoch_counter,
            train_data,
            valid_data,
            train_loader_kwargs=(
                hparams["dataloader_options"]
            ),
            valid_loader_kwargs=(
                hparams["dataloader_options"]
            ),
        )
