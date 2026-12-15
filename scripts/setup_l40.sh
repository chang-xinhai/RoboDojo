#!/usr/bin/env bash
# One-command pku-l40 environment setup & verification for RoboExact teammates.
# Safe to `source scripts/setup_l40.sh` in both bash and zsh (does NOT leak `set -euo pipefail` into caller shell).
# Safe for multi-user servers: isolates caches per-user under /tmp/roboexact_cache_${USER} and never mutates /data/bupt/IsaacLab/.venv.

if [ -n "${BASH_VERSION:-}" ]; then
  _ROBOEXACT_SRC="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  _ROBOEXACT_SRC="${(%):-%x}"
else
  _ROBOEXACT_SRC="$0"
fi
REPO_ROOT="$(cd "$(dirname "$_ROBOEXACT_SRC")/.." && pwd)"
unset _ROBOEXACT_SRC

_USER_TAG="${USER:-user}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/roboexact_cache_${_USER_TAG}}"
export WARP_CACHE_DIR="${WARP_CACHE_DIR:-$XDG_CACHE_HOME/warp}"
export FLASHTAC_STENCILS_DIR="${FLASHTAC_STENCILS_DIR:-$REPO_ROOT/assets/stencils}"
export OMNI_KIT_ACCEPT_EULA=YES
# IMPORTANT: Keep CUDA_VISIBLE_DEVICES unset so NVIDIA Isaac Sim 6.2 RTX matches Vulkan and CUDA GPUs!
unset CUDA_VISIBLE_DEVICES
export ROBOEXACT_EXCLUDED_GPUS="${ROBOEXACT_EXCLUDED_GPUS:-3,4}"
export ROBOEXACT_DEVICE="${ROBOEXACT_DEVICE:-cuda:0}"
mkdir -p "$WARP_CACHE_DIR" "$FLASHTAC_STENCILS_DIR"
unset _USER_TAG

# Resolve shared third-party dependencies cleanly on fresh teammate clones on pku-l40
_SHARED_BASE="${ROBOEXACT_SHARED_DEPS_ROOT:-/data/bupt/xinhai/RoboExact}"
_FLASHTAC_SRC="$REPO_ROOT/third_party/flashtac/src"
[ -d "$_FLASHTAC_SRC" ] || _FLASHTAC_SRC="$_SHARED_BASE/third_party/flashtac/src"
_CUROBO_SRC="$REPO_ROOT/third_party/curobo"
[ -d "$_CUROBO_SRC" ] || _CUROBO_SRC="$_SHARED_BASE/third_party/curobo"
_EXTRA_DEPS="$REPO_ROOT/.deps"
[ -d "$_EXTRA_DEPS" ] || _EXTRA_DEPS="$_SHARED_BASE/.deps"

# Auto-link official FR3 Duo USD & Franka Hand CAD assets on fresh teammate clones
mkdir -p "$REPO_ROOT/assets/robots"
for _robot_asset in fr3_duo_usd franka_description; do
  if [ ! -e "$REPO_ROOT/assets/robots/$_robot_asset" ] && [ -d "$_SHARED_BASE/assets/robots/$_robot_asset" ]; then
    ln -s "$_SHARED_BASE/assets/robots/$_robot_asset" "$REPO_ROOT/assets/robots/$_robot_asset"
  fi
done
unset _robot_asset

if [ ! -d "$_FLASHTAC_SRC" ] || [ ! -d "$_CUROBO_SRC" ]; then
  echo "[RoboExact] ERROR: Missing third_party/flashtac or third_party/curobo."
  echo "  Either clone them into $REPO_ROOT/third_party/ or set ROBOEXACT_SHARED_DEPS_ROOT."
  return 1 2>/dev/null || exit 1
fi

PYTHON_BIN="${ROBOEXACT_PYTHON:-/data/bupt/IsaacLab/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT:$_FLASHTAC_SRC:$_CUROBO_SRC:$_EXTRA_DEPS:${PYTHONPATH:-}"
unset _SHARED_BASE _FLASHTAC_SRC _CUROBO_SRC _EXTRA_DEPS

echo "[RoboExact] Repo:   $REPO_ROOT"
echo "[RoboExact] Python: $PYTHON_BIN"
echo "[RoboExact] Cache:  $XDG_CACHE_HOME"
echo "[RoboExact] GPU:    ROBOEXACT_DEVICE=$ROBOEXACT_DEVICE (CUDA_VISIBLE_DEVICES unset for Isaac Sim RTX; skip broken GPUs 3 & 4!)"

# Compile 4.25 mm GelSight Mini Schur stencil if not yet cached
STENCIL="$FLASHTAC_STENCILS_DIR/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz"
if [ ! -f "$STENCIL" ]; then
  echo "[RoboExact] Compiling official 4.25 mm GelSight Mini Schur stencil..."
  "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from flashtac.sensor_compiler import AutoSchurCompiler, SensorSpec
spec = SensorSpec(
    name="gelsight_mini_4p25mm_32x24_nu045",
    geometry="planar",
    thickness_m=0.00425,
    E_pa=2.0e5,
    nu=0.45,
    dims={"Lx": 0.02525, "Ly": 0.02075},
    grid_shape=(24, 32),
    nz_layers=6,
    error_budget_eps=0.03,
    description="Commercial GelSight Mini 4.25 mm elastomer (25.25x20.75x4.25 mm, E=0.20 MPa, nu=0.45)",
)
comp = AutoSchurCompiler(backend="auto", verify_3d_parity=False)
prof = comp.compile(spec)
out = Path(os.environ["FLASHTAC_STENCILS_DIR"]) / "gelsight_mini_4p25mm_32x24_nu045.flashtac.npz"
comp.export_profile(prof, out)
print(f"[RoboExact] Compiled stencil -> {out} (K_opt={prof.selected_K})")
PY
fi

"$PYTHON_BIN" -c "
import torch, newton, warp, flashtac, curobo, h5py, roboexact
from roboexact.core.gpu_guard import select_healthy_cuda_device
dev = select_healthy_cuda_device()
print('[RoboExact] Stack verified OK! Healthy device:', dev, '| GPU:', torch.cuda.get_device_name(dev))
"
