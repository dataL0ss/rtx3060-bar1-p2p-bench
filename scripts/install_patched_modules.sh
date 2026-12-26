#!/usr/bin/env bash
# Install compiled BAR1-P2P NVIDIA open kernel modules on Arch/Omarchy Linux.
# Usage: sudo ./scripts/install_patched_modules.sh /path/to/open-gpu-kernel-modules/kernel-open
set -euo pipefail

BUILD_DIR="${1:-./open-gpu-kernel-modules/kernel-open}"
KVER="$(uname -r)"
EXTRAMOD="/usr/lib/modules/${KVER}/extramodules"
BACKUP_DIR="/var/backups/nvidia-open-stock/${KVER}"
MODULES=(nvidia nvidia-drm nvidia-modeset nvidia-peermem nvidia-uvm)

if [[ $EUID -ne 0 ]]; then
  exec sudo "$0" "$@"
fi

for m in "${MODULES[@]}"; do
  if [[ ! -f "${BUILD_DIR}/${m}.ko" ]]; then
    echo "ERROR: Missing compiled module ${BUILD_DIR}/${m}.ko" >&2
    exit 1
  fi
done

if [[ ! -d "${BACKUP_DIR}" ]]; then
  mkdir -p "${BACKUP_DIR}"
  cp -a "${EXTRAMOD}"/nvidia*.ko.zst "${BACKUP_DIR}/"
  echo "Backed up stock modules to ${BACKUP_DIR}."
fi

for m in "${MODULES[@]}"; do
  zstd -q -f -T0 "${BUILD_DIR}/${m}.ko" -o "${EXTRAMOD}/${m}.ko.zst"
  chmod 644 "${EXTRAMOD}/${m}.ko.zst"
done

depmod -a "${KVER}"

if command -v omarchy-boot-rebuild >/dev/null 2>&1; then
  omarchy-boot-rebuild
elif command -v mkinitcpio >/dev/null 2>&1; then
  mkinitcpio -P
fi

echo "Done. Reboot to load the patched BAR1-P2P kernel modules."
