FROM registry.redhat.io/rhoai/odh-training-cuda128-torch28-py312-rhel9:v3.0

USER 0

# Supprimer cuda-compat (Error 804 sur GeForce RTX 5090 Blackwell)
RUN rm -rf /usr/local/cuda/compat

# SpeechBrain + dépendances (soundfile embarque libsndfile via pip)
RUN pip install --no-cache-dir --no-deps --index-url https://pypi.org/simple/ speechbrain && \
    pip install --no-cache-dir --index-url https://pypi.org/simple/ \
    hyperpyyaml sentencepiece huggingface_hub \
    scipy joblib soundfile datasets tqdm mlflow-skinny

# Code training
WORKDIR /workspace
COPY train.py multi_dataset_prepare.py codec_augment.py post_training.py ./
COPY hparams/ hparams/

# Sécurité OpenShift (UID arbitraire sous GID 0)
RUN chgrp -R 0 /workspace && chmod -R g=u /workspace

ENV TORCH_CUDA_ARCH_LIST="12.0" \
    PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/cuda/lib64"

USER 1001
