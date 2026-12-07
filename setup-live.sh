#!/bin/bash
# Configure une Fedora live pour l'entraînement
# ECAPA-TDNN depuis le disque externe.
#
# Usage (en root ou sudo) :
#   ./setup-live.sh
#
# Prérequis : le disque externe monté, accès
# Internet pour installer les paquets.

set -euo pipefail

DISK="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Setup Fedora Live ==="
echo "Disque externe : $DISK"
echo

# 1. RPMFusion (nécessaire pour kmod/akmod-nvidia)
echo "[1/5] RPMFusion..."
FEDORA=$(rpm -E %fedora)
sudo dnf install -y \
    "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-${FEDORA}.noarch.rpm" \
    "https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-${FEDORA}.noarch.rpm" \
    2>/dev/null || true

# 2. Driver NVIDIA
echo "[2/5] NVIDIA driver..."
if sudo dnf install -y kmod-nvidia 2>/dev/null
then
    echo "  kmod-nvidia (pré-compilé) OK"
else
    echo "  kmod indisponible, compilation akmod..."
    sudo dnf install -y akmod-nvidia
    sudo akmods --force
fi

# 3. Charger le module kernel
echo "[3/5] Chargement module NVIDIA..."
sudo modprobe nvidia || {
    echo "ERREUR: modprobe nvidia échoué"
    echo "Le kernel live ne correspond peut-être"
    echo "pas aux modules pré-compilés."
    echo "Essayer: sudo akmods --force"
    exit 1
}
nvidia-smi && echo "  GPU OK"

# 4. NVIDIA Container Toolkit (dépôt NVIDIA)
echo "[4/5] NVIDIA Container Toolkit..."
curl -s -L \
    https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
    | sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo \
    > /dev/null
sudo dnf install -y nvidia-container-toolkit
sudo nvidia-ctk cdi generate \
    --output=/etc/cdi/nvidia.yaml
echo "  CDI configuré"

# 5. Podman : utiliser le disque externe
echo "[5/5] Chargement image container..."
PODMAN_ROOT="$DISK/.podman"
mkdir -p "$PODMAN_ROOT"

podman --root "$PODMAN_ROOT" load \
    -i "$DISK/ecapa-training/ecapa-train.tar"

echo
echo "=== Setup terminé ==="
echo
echo "Pour lancer l'entraînement :"
echo "  cd $DISK/ecapa-training"
echo "  ECAPA_DATA_DIR=$DISK/datasets \\"
echo "  ECAPA_WORK_DIR=$DISK/ecapa-work \\"
echo "  PODMAN_ROOT=$PODMAN_ROOT \\"
echo "  ./train-ecapa.sh \\"
echo "    hparams/train-ecapa-baseline.yaml"
