FROM nvcr.io/nvidia/pytorch:26.03-py3

# PyTorch standard (ABI compatible torchaudio)
RUN pip install --no-cache-dir --force-reinstall \
    torch torchaudio torchvision

# SpeechBrain + dépendances
RUN pip install --no-cache-dir --no-deps speechbrain
RUN pip install --no-cache-dir \
    hyperpyyaml sentencepiece huggingface_hub \
    scipy joblib soundfile datasets tqdm

WORKDIR /workspace
