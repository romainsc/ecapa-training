import random

import torch
import torchaudio


class CodecAugment(torch.nn.Module):

    def __init__(self, sample_rate=16000):
        super().__init__()
        self.sample_rate = sample_rate

        self.mulaw_enc = torchaudio.transforms.MuLawEncoding(256)
        self.mulaw_dec = torchaudio.transforms.MuLawDecoding(256)

        self.down_8k = torchaudio.transforms.Resample(sample_rate, 8000)
        self.up_8k = torchaudio.transforms.Resample(8000, sample_rate)
        self.down_12k = torchaudio.transforms.Resample(sample_rate, 12000)
        self.up_12k = torchaudio.transforms.Resample(12000, sample_rate)

    def _apply_mulaw(self, x):
        return self.mulaw_dec(self.mulaw_enc(x.clamp(-1, 1)))

    def _apply_bw8k(self, x):
        return self.up_8k(self.down_8k(x))

    def _apply_bw12k(self, x):
        return self.up_12k(self.down_12k(x))

    def _apply_mulaw_bw8k(self, x):
        return self._apply_mulaw(self._apply_bw8k(x))

    def forward(self, waveforms, lengths):
        if not self.training:
            return waveforms, lengths

        batch_size = waveforms.shape[0]
        out = waveforms.clone()

        codecs = [
            self._apply_mulaw,
            self._apply_bw8k,
            self._apply_bw12k,
            self._apply_mulaw_bw8k,
        ]
        # 25% pass-through
        passthrough_prob = 0.25

        for i in range(batch_size):
            if random.random() < passthrough_prob:
                continue
            codec_fn = random.choice(codecs)
            orig_len = out[i].shape[-1]
            augmented = codec_fn(out[i])
            # resample peut changer la longueur de ±1 sample
            if augmented.shape[-1] > orig_len:
                augmented = augmented[..., :orig_len]
            elif augmented.shape[-1] < orig_len:
                pad = orig_len - augmented.shape[-1]
                augmented = torch.nn.functional.pad(
                    augmented, (0, pad)
                )
            out[i] = augmented

        return out, lengths
