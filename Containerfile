# Image ECAPA-TDNN training pour RHOAI (E17.25)
#
# NVIDIA PyTorch + SpeechBrain + code training ECAPA-TDNN.
# Le code est embarqué dans l'image (rebuild pour chaque modif).
#
# === Option 1 : base RHOAI (désactivée — E13.41) ===
# L'image RHOAI n'inclut pas le support Blackwell (sm_120).
# Error 804 sur RTX 5090. Inutilisable tant que Red Hat ne met
# pas à jour le CUDA toolkit.
# FROM registry.redhat.io/rhoai/odh-th-torch-cuda-py312-rhel9@sha256:6e5cdb309c3916b8887dbddb38eefc2844f16b1a143b05ef8ab103be945a6842
#
# === Option 2 (défaut) : base NVIDIA PyTorch ===
# Support Blackwell sm_120, validé sur predatai RTX 5090.
FROM nvcr.io/nvidia/pytorch:26.03-py3

# SpeechBrain + dépendances (--no-deps pour éviter conflit PyTorch)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps speechbrain && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

# Code training ECAPA-TDNN (depuis le dépôt ecapa-training)
WORKDIR /workspace
COPY train.py multi_dataset_prepare.py codec_augment.py post_training.py ./
COPY hparams/ hparams/
