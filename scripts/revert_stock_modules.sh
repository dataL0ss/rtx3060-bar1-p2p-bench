#!/usr/bin/env bash
# Revert to stock NVIDIA open kernel modules on Arch/Omarchy Linux.
set -euo pipefail

KVER="$(uname -r)"
EXTRAMOD="/usr/lib/modules/${KVER}/extramodules"
BACKUP_DIR="/var/backups/nvidia-open-stock/${KVER}"

if [[ $EUID -ne 0 ]]; then
  exec sudo "$0" "$@"
fi

if [[ -d "${BACKUP_DIR}" ]]; then
  cp -a "${BACKUP_DIR}"/nvidia*.ko.zst "${EXTRAMOD}/"
  echo "Restored stock modules from ${BACKUP_DIR}."
else
  echo "No backup found at ${BACKUP_DIR}; reinstall your distribution's nvidia-open package." >&2
  exit 1
fi

depmod -a "${KVER}"

if command -v omarchy-boot-rebuild >/dev/null 2>&1; then
  omarchy-boot-rebuild
elif command -v mkinitcpio >/dev/null 2>&1; then
  mkinitcpio -P
fi

echo "Reverted to stock modules. Reboot to apply."
