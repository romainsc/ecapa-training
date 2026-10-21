#!/bin/bash
# Entraîne ECAPA-TDNN dans un container Podman GPU.
#
# Usage:
#   ./train-ecapa.sh [hparams_yaml]
#
# Exemples:
#   ./train-ecapa.sh                           # codec (défaut)
#   ./train-ecapa.sh hparams/train-ecapa-baseline.yaml
#
# Prérequis :
#   ./download-all-datasets.sh
#
# L'image est construite au premier lancement
# (~5 min) puis réutilisée.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${ECAPA_DATA_DIR:-/data/datasets}"
IMAGE="ecapa-train:latest"
CONTAINER="ecapa-train"
HPARAMS="${1:-hparams/train-ecapa-codec.yaml}"

if [ ! -d "$DATA_DIR" ]; then
    echo "ERREUR: $DATA_DIR introuvable"
    echo "Monter le disque externe d'abord"
    exit 1
fi

if ! podman image exists "$IMAGE"; then
    echo "=== Construction de l'image ==="
    echo "  (première fois, ~5 min)"
    podman build -t "$IMAGE" \
        -f "$SCRIPT_DIR/Containerfile" \
        "$SCRIPT_DIR"
    echo "  Image $IMAGE construite."
    echo
fi

podman rm "$CONTAINER" 2>/dev/null || true

echo "=== ECAPA-TDNN Training ==="
echo "Image     : $IMAGE"
echo "Container : $CONTAINER"
echo "Données   : $DATA_DIR"
echo "YAML      : $HPARAMS"
echo "Résultats : results/"
echo
echo "Suivre  : podman logs -f $CONTAINER"
echo "Arrêter : podman stop $CONTAINER"
echo

podman run -d \
    --name "$CONTAINER" \
    --device nvidia.com/gpu=all \
    --security-opt=label=disable \
    -v "$SCRIPT_DIR:/workspace:rw" \
    -v "$DATA_DIR:/data:rw" \
    --shm-size=4g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$IMAGE" \
    bash -c "
cd /workspace
python train.py $HPARAMS \
    --data_folder=/data \
    --device=cuda
echo '=== Training terminé ==='
"

echo "Container $CONTAINER lancé."
