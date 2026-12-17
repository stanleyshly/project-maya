#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() {
  cat <<'HELP'
Usage: tools/ds4/download-tmpfs.sh [--root TMPFS] [--reserve-gib N]
       [--download-only | --setup-only | --plan | --status] [-- MAYA_SETUP_OPTIONS...]

Stages DeepSeek-V4.1-Flash-1214 UD-Q8_K_XL (without its MXFP8 table shard),
Maya's Q6_K Engram tables, the 1214 vision tower and DSpark in a private
directory on an existing tmpfs (default /dev/shm), then runs Maya setup
without starting the server.
--download-only stages the files without a GPU. --setup-only uses staged files.
--plan lists the artifacts and setup command without writing or downloading.
--reserve-gib leaves tmpfs and system RAM headroom during staging (default 32).
MAYA_TMPFS_DOWNLOAD_WORKERS sets concurrent shard transfers (default 8).
After --, pass Maya setup options such as --gpus 0,1 or --context 262144.
HELP
}

fail() { printf '%s\n' "$*" >&2; exit 1; }

root=${MAYA_TMPFS_ROOT:-/dev/shm}
reserve=${MAYA_TMPFS_RESERVE_GIB:-32}
mode=all
hardware=()
while (($#)); do
  case "$1" in
    --root) root=${2:?Missing tmpfs root}; shift 2 ;;
    --reserve-gib) reserve=${2:?Missing reserve in GiB}; shift 2 ;;
    --download-only|--setup-only|--plan|--status)
      [[ $mode == all ]] || fail 'Use only one mode.'
      mode=${1#--}; shift ;;
    -h|--help) usage; exit ;;
    --) shift; break ;;
    *) fail "Unknown option: $1" ;;
  esac
done
while (($#)); do
  case "$1" in
    --gpu|--gpus|--context|--nvcc|--host-compiler|--vram-reserve-mib|--port)
      hardware+=("$1" "${2:?Missing Maya setup option value}")
      shift 2 ;;
    *) fail "Unsupported setup option: $1" ;;
  esac
done
[[ $reserve =~ ^[0-9]+$ ]] || fail 'Reserve must be a nonnegative integer in GiB.'
root=$(realpath -e -- "$root")
[[ -d $root && $(stat -f -c %T -- "$root") == tmpfs ]] || fail "Expected a tmpfs directory: $root"

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo"
uid=$(id -u)
stage="$root/maya-ds4-1214-q8-$uid"
models="$stage/models"
family="$models/DeepSeek-V4.1-Flash-1214-GGUF"
quant="$family/UD-Q8_K_XL"
# Copy mode puts the routed experts in NUMA-local RAM with a worker pool per
# part. Let the engine choose the part count from the cores it can use.
# Use F32 reductions and the exact two-GPU reduction kernels.
setup=(python3 -B "$repo/maya.py" --setup --yes --no-start
  --model DeepSeek-V4.1-Flash-1214 --ds4-quant 1214-gguf-q8
  --models-dir "$models" --model-dir "$quant"
  --parallel 1 --drafting on --mmap-experts off --fast-prefill off --ablation off
  --env "DS4_RAM_MARGIN_GB=$reserve"
  --env DS4_FLOW_COPY_DMA=1 --env MAYA_DS4_COPY_SWAP=1
  --env MAYA_DS4_LANE_PARITY=1
  --env DS4_AR_F16=0 --env MAYA_DS4_AR2=1 --env MAYA_DS4_AR2_DECODE=1 --env MAYA_DS4_AR_POST=1
  --env MAYA_DS4_SLOT_KEEP=1 --env MAYA_DS4_KEEP_THINKING=1
  --env MAYA_DS4_SLOT_CAP=8 --env MAYA_DS4_SLOT_GB=16 --env MAYA_DS4_SLOT_RAM_GB=16
  --env "MAYA_DS4_SLOT_DIR=$quant/maya-ds4/slots")

if [[ $mode == plan ]]; then
  printf 'Setup command:'
  printf ' %q' "${setup[@]}" "${hardware[@]}"
  printf '\n'
elif [[ $mode != status ]]; then
  mkdir -m 700 -- "$stage" 2>/dev/null || [[ -d $stage ]] || fail "Cannot create $stage"
  [[ ! -L $stage && $(stat -c '%u:%a' -- "$stage") == "$uid:700" ]] ||
    fail "Expected a private staging directory owned by UID $uid: $stage"
  exec 9>"$stage/.lock"
  flock -x 9
fi

python3 -Bu - "$mode" "$root" "$quant" "$reserve" <<'PY'
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import maya

mode, root, quant, reserve = sys.argv[1:]
root, quant = Path(root), Path(quant)
gib = 1 << 30
reserve = int(reserve)
quant_key = "1214-gguf-q8"
# Setup reads Maya's Q6_K tables from <quant>/../Engram-Q6_K in place of the
# GGUF's own MXFP8 table shard, so that shard is never downloaded.
gguf = maya.ds4_gguf_model(quant_key)
own_table = maya.ds4_own_table(quant_key)
if gguf is not None and own_table:
    gguf = maya.ds4_trim_files(gguf, [own_table])
stage = (
    ("DeepSeek UD-Q8_K_XL", quant, gguf),
    ("Q6_K Engram tables", quant.parent / "Engram-Q6_K", maya.ds4_1214_side("tables")),
    ("DSpark", quant.parent / "dspark", maya.ds4_quant_drafter(quant_key)),
    ("Vision tower", maya.ds4_vision_dir(quant), maya.ds4_vision_1214_model(quant_key)),
)
for label, _, model in stage:
    if model is None:
        raise SystemExit(f"The pinned 1214 {label} manifest is missing.")

device = root.stat().st_dev
remaining = 0
pending = []
complete = []
for label, folder, model in stage:
    if mode == "plan":
        print(f"{label}: {model['download_gb']:.2f} GB from {model['repo']} @ {model['revision']}")
        for name in model["files"]:
            print(f"  {maya.file_url(model, name)}")
        continue
    for path in (folder, *folder.parents):
        if path == root:
            break
        if path.is_symlink() or (path.exists() and (not path.is_dir() or path.stat().st_dev != device)):
            raise SystemExit(f"Expected a directory on the staging tmpfs: {path}")
    files = [folder / name for name in model["files"]]
    for path in files:
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_dev != device)):
            raise SystemExit(f"Expected a regular file on the staging tmpfs: {path}")
    missing = [path for path in files if maya.file_incomplete(model, path)]
    print(f"{label}: {len(files) - len(missing)}/{len(files)} staged at {folder}")
    complete.extend((path, model["sha256"][path.name]) for path in files if path not in missing)
    if missing:
        pending.append((label, folder, sorted(files, key=lambda path: -model["files"][path.name]), model))
        remaining += sum(
            model["files"][path.name] - min(path.stat().st_size, model["files"][path.name])
            if path.exists() else model["files"][path.name]
            for path in missing
        )

if mode in ("status", "plan"):
    if mode == "status":
        print(f"Tmpfs free: {shutil.disk_usage(root).free / gib:.1f} GiB")
    sys.exit()
if mode == "setup-only" and pending:
    raise SystemExit("Staging is incomplete. Run with --download-only first.")
for path, checksum in complete:
    # An interrupted transfer can leave a full-size file before Maya records
    # its checksum. Cached verification avoids hashing unchanged shards twice.
    if not maya.sha256_checked(path, checksum):
        raise SystemExit(f"Checksum mismatch for {path}. Replace the damaged file and retry.")
if pending:
    workers = os.environ.get("MAYA_TMPFS_DOWNLOAD_WORKERS", "8")
    if not workers.isdecimal() or int(workers) < 1:
        raise SystemExit("MAYA_TMPFS_DOWNLOAD_WORKERS must be a positive integer.")
    maya.DL_JOBS = int(workers)
    free = shutil.disk_usage(root).free
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(line.split()[1]) * 1024 for line in meminfo if line.startswith("MemAvailable:"))
    if min(free, available) < remaining + reserve * gib:
        raise SystemExit(
            f"Need {remaining / gib:.1f} GiB for the remaining files plus {reserve} GiB headroom. "
            f"Tmpfs free: {free / gib:.1f} GiB. RAM available: {available / gib:.1f} GiB."
        )
    for label, folder, files, model in pending:
        if not maya.offer_download(SimpleNamespace(download_model=True), label, folder, files, model):
            raise SystemExit(f"{label} could not be staged.")
PY

case "$mode" in
  all|setup-only)
    "${setup[@]}" "${hardware[@]}"
    python3 -B - "$quant/maya-ds4" <<'PY'
import sys
from pathlib import Path

import maya

pack = Path(sys.argv[1])
if not maya.ds4_pack_has_vision(pack):
    raise SystemExit(f"Maya setup did not add vision to {pack}.")
if not maya.CDS.has_drafter({"args": ["--pack", str(pack)]}):
    raise SystemExit(f"Maya setup did not add DSpark to {pack}.")
PY
    ;;
esac
