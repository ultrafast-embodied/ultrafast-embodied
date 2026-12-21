#!/usr/bin/env bash
# CPU-only staging. No model or Libero asset downloads.
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ ! -f "$ISAAC/gr00t/model/gr00t_n1d7/gr00t_n1d7.py" ]]; then
    [[ "$ISAAC" == "$WORK/isaac" && ! -e "$ISAAC" ]]
    git init -q "$ISAAC"
    git -C "$ISAAC" remote add origin https://github.com/NVIDIA/Isaac-GR00T.git
    git -C "$ISAAC" sparse-checkout set gr00t
    git -C "$ISAAC" fetch --depth 1 --filter=blob:none origin c56f54128d92f743889b7e4cecfc1ceafd88739e
    git -C "$ISAAC" checkout --detach FETCH_HEAD
fi
if [[ -d "$ISAAC/.git" ]]; then
    test "$(git -C "$ISAAC" rev-parse HEAD)" = c56f54128d92f743889b7e4cecfc1ceafd88739e
fi
if [[ "$COSMOS" == "$WORK/cosmos" ]]; then
    mkdir -p "$COSMOS"
    while read -r hash file; do
        if [[ ! -s "$COSMOS/$file" ]]; then
            curl --retry 2 --max-time 90 -fsSL "https://modelscope.cn/models/nv-community/Cosmos-Reason2-2B/resolve/master/$file" -o "$COSMOS/$file.partial"
            printf '%s  %s\n' "$hash" "$COSMOS/$file.partial" | sha256sum -c -
            mv -n "$COSMOS/$file.partial" "$COSMOS/$file"
        fi
    done < "$SRC/cosmos.sha256"
fi
(cd "$COSMOS" && sha256sum -c "$SRC/cosmos.sha256")
(cd "$CHECKPOINT" && sha256sum -c "$SRC/weights.sha256")
(cd "$ASSETS" && sha256sum -c "$SRC/frames.sha256")
if [[ "${1:-}" == "--sim" ]]; then
    dir=${LIBERO_REPO:-$WORK/sim}
    data=${LIBERO_DATA:-$(dirname "$ASSETS")/sim/LIBERO/libero/libero}
    if [[ ! -f "$dir/libero/libero/benchmark/__init__.py" ]]; then
        [[ "$dir" == "$WORK/sim" ]]
        mkdir -p "$dir"
        tar xzf "$ASSETS/libero.tar.gz" -C "$dir" --strip-components=1 --wildcards '*/libero/*.py' '*/LICENSE'
    fi
    for n in assets bddl_files init_files;do
        [[ -d "$data/$n" ]]
        if [[ ! -e "$dir/libero/libero/$n" && "$dir" == "$WORK/sim" ]];then
            ln -s "$data/$n" "$dir/libero/libero/$n"
        fi
    done
fi
