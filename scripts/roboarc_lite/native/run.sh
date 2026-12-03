#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${ROBOARC_ROOT:?set ROBOARC_ROOT to the source checkout}")
base=${1:?supply the canonical puzzle ID}
base=${base#roboarc-}
dest=$(realpath -m "${2:?supply the run output directory}")
instance=$(realpath "${3:?supply the frozen instance directory}")
renderer=${4:-nyx}
here=$(cd "$(dirname "$0")" && pwd)
taskdir="$src/tasks/roboarc-$base-privileged"
revision=$(git -C "$src" rev-parse HEAD)
image=$(awk '/^FROM /{print $2;exit}' "$taskdir/environment/Dockerfile")
cap=$(awk '/^ENV RCB_MAX_STEPS=/{sub(/^ENV RCB_MAX_STEPS=/,""); print $1;exit}' "$taskdir/tests/Dockerfile")
budget=$(awk '/^ENV /{for (i=2;i<=NF;i++) if ($i ~ /^RCB_VERIFIER_BUDGET_S=/) {split($i, value, "="); print value[2]; exit}}' "$taskdir/tests/Dockerfile")
: "${budget:?missing verifier wall budget in the shipped Dockerfile}"
mkdir -p "$dest"
if [[ -e "$dest/manifest.json" || -e "$dest/frames.csv" ]]; then
    echo "Output directory already contains a run: $dest" >&2
    exit 2
fi
options=(--rm --network none --cpus="${NATIVE_CPUS:-3}" --pids-limit=512 --shm-size=512m -u "$(id -u):$(id -g)"
    -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/cache -e CUDA_CACHE_PATH=/tmp/cache/nv -e ROBOARC_REPO=/src -e PYTHONPATH=/src:/opt/topogym
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e LP_NUM_THREADS=2
    -e OPENBLAS_CORETYPE=Haswell -e NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR
    -e RCB_SESSION_LOG= -e RCB_MAX_STEPS="$cap" -e RCB_VERIFIER_BUDGET_S="$budget" -e SOURCE_REVISION="$revision" -e OFFICIAL_IMAGE="$image" -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl
    -v "$src:/src:ro" -v "$instance/instance.json:/app/instance.json:ro" -v "$instance/instance_assets:/app/instance_assets:ro" -v "$taskdir/environment/runtime_binding.json:/app/runtime_binding.json:ro"
    -v "$here:/driver:ro" -v "$dest:/out" -w /tmp)
trajectory_args=()
if [[ -n "${NATIVE_TRAJECTORY:-}" ]]; then
    trajectory=$(realpath -e "$NATIVE_TRAJECTORY")
    [[ -f "$trajectory" ]]
    options+=(-v "$trajectory:/input/trajectory.npz:ro")
    trajectory_args=(--trajectory /input/trajectory.npz)
fi
if [[ "$renderer" == "nyx" || "$base" == blanket-* ]]; then
    # The published blanket dynamics use CUDA even with the software rasterizer.
    min_free=${NATIVE_GPU_MIN_FREE_MIB:-3072}
    until (( $(nvidia-smi --id="${NATIVE_GPU_ID:-0}" --query-gpu=memory.free --format=csv,noheader,nounits) >= min_free )); do
        echo "Waiting for $min_free MiB GPU memory for $base ($renderer)" >&2
        sleep 12
    done
    options+=(--gpus "device=${NATIVE_GPU_ID:-0}" -e NATIVE_GPU_MIN_FREE_MIB="$min_free")
fi
if [[ "$renderer" != "nyx" ]]; then
    options+=(-e RCB_RENDER=off -e EGL_PLATFORM=surfaceless -e LIBGL_ALWAYS_SOFTWARE=1
              -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json)
fi
exec docker run "${options[@]}" "$image" timeout --kill-after=10s "$budget" python -u /driver/replay.py "roboarc-$base" --renderer "$renderer" "${trajectory_args[@]}" "${@:5}"
