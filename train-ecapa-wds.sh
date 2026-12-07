#!/bin/bash
# Entraîne ECAPA-TDNN avec WebDataset (shards tar).
#
# Usage:
#   ./train-ecapa-wds.sh [hparams_yaml]
#
# Exemples:
#   ./train-ecapa-wds.sh hparams/train-ecapa-baseline.yaml
#   ./train-ecapa-wds.sh hparams/train-ecapa-codec.yaml
#
# Variables d'environnement :
#   ECAPA_DATA_DIR  — répertoire des datasets HF
#   ECAPA_WORK_DIR  — répertoire de travail (wav,
#                     bruit, RIR)
#   ECAPA_WDS_DIR   — répertoire des shards
#                     WebDataset (tar)
#   PODMAN_ROOT     — stockage podman alternatif
#                     (Fedora live : disque externe)
#
# Prérequis :
#   - Shards générés par pack_webdataset.py
#   - Image ecapa-train:wds construite

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${ECAPA_DATA_DIR:-/data/datasets}"
WORK_DIR="${ECAPA_WORK_DIR:-${DATA_DIR%/*}/ecapa-work}"
WDS_DIR="${ECAPA_WDS_DIR:-/home/romain/ecapa-webdataset}"
IMAGE="ecapa-train:wds"
CONTAINER="ecapa-train"
PODMAN_OPTS=""
if [ -n "${PODMAN_ROOT:-}" ]; then
    PODMAN_OPTS="--root $PODMAN_ROOT"
fi
HPARAMS="${1:-hparams/train-ecapa-baseline.yaml}"

if [ ! -d "$DATA_DIR" ]; then
    echo "ERREUR: $DATA_DIR introuvable"
    echo "Monter le disque externe d'abord"
    exit 1
fi

if [ ! -d "$WDS_DIR" ]; then
    echo "ERREUR: $WDS_DIR introuvable"
    echo "Générer les shards avec pack_webdataset.py"
    exit 1
fi

mkdir -p "$WORK_DIR"

if ! podman $PODMAN_OPTS image exists "$IMAGE"; then
    echo "=== Construction de l'image ==="
    podman $PODMAN_OPTS build -t "$IMAGE" \
        -f "$SCRIPT_DIR/Containerfile" \
        "$SCRIPT_DIR"
    echo "  Image $IMAGE construite."
    echo
fi

podman $PODMAN_OPTS rm "$CONTAINER" 2>/dev/null || true

SHARD_COUNT=$(ls "$WDS_DIR"/shard-*.tar 2>/dev/null | wc -l)

echo "=== ECAPA-TDNN Training (WebDataset) ==="
echo "Image     : $IMAGE"
echo "Container : $CONTAINER"
echo "Données   : $DATA_DIR"
echo "Travail   : $WORK_DIR"
echo "Shards    : $WDS_DIR ($SHARD_COUNT shards)"
echo "YAML      : $HPARAMS"
echo "Résultats : results/"
echo
echo "Suivre  : podman logs -f $CONTAINER"
echo "Arrêter : podman stop $CONTAINER"
echo

podman $PODMAN_OPTS run -d \
    --name "$CONTAINER" \
    --device nvidia.com/gpu=all \
    --security-opt=label=disable \
    -v "$SCRIPT_DIR:/workspace:rw" \
    -v "$DATA_DIR:/data:ro" \
    -v "$WORK_DIR:/work:rw" \
    -v "$WDS_DIR:/work/webdataset:ro" \
    --shm-size=16g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$IMAGE" \
    bash -c "
cd /workspace
python train_webdataset.py $HPARAMS \
    --data_folder=/data \
    --work_folder=/work \
    --device=cuda
echo '=== Training terminé ==='
OUTDIR=\$(grep '^output_folder:' $HPARAMS \
    | head -1 | sed 's/.*!ref //' \
    | sed 's/<seed>/1986/')
python post_training.py \
    \$OUTDIR /data /work
echo '=== Post-training terminé ==='
"

echo "Container $CONTAINER lancé."
