# Sourced by sbatch_ordering.sh and launch_workers.sh.
#
# Slurm batch scripts run in a NON-INTERACTIVE shell, which does not source
# ~/.bashrc -- and that is where `conda init` installs its shell hook. So conda
# works on the login node but is absent inside a job. The fix is to source
# ~/.bashrc explicitly and then install the hook, matching the pattern already
# proven to work on this account.
#
# Resolution order:
#   1. ~/.bashrc + `conda shell.bash hook`   (primary; mirrors the login shell)
#   2. $CONDA_SH                              (explicit conda.sh path)
#   3. conda.sh derived from `conda info --base` / $CONDA_EXE
#   4. environment modules                    (last: a module may provide a
#      DIFFERENT conda base than the one that created your env, which activates
#      cleanly but leaves an interpreter without your packages)
#
# Always ends by pinning $PYTHON_BIN and proving the stack imports, so a bad
# activation fails here rather than as a ModuleNotFoundError much later.

activate_conda() {
  local env_name="${1:?activate_conda needs an env name}"
  local ok=0 had_u=0 base="" c

  # ~/.bashrc frequently references unset variables; do not let `set -u` abort.
  [[ $- == *u* ]] && had_u=1
  set +u

  # 1. Login-shell pattern.
  if [[ -f "$HOME/.bashrc" ]]; then
    source "$HOME/.bashrc" >/dev/null 2>&1 || true
  fi
  if command -v conda >/dev/null 2>&1; then
    if eval "$(conda shell.bash hook)" 2>/dev/null; then
      ok=1; echo "[conda] ~/.bashrc + conda shell.bash hook"
    fi
  fi

  # 2. Explicit conda.sh.
  if (( ! ok )) && [[ -n "${CONDA_SH:-}" ]]; then
    if [[ -f "$CONDA_SH" ]]; then
      source "$CONDA_SH" && ok=1 && echo "[conda] sourced CONDA_SH=$CONDA_SH"
    else
      echo "[conda] CONDA_SH=$CONDA_SH does not exist" >&2
    fi
  fi

  # 3. Derive conda.sh from whatever conda is visible.
  if (( ! ok )); then
    if command -v conda >/dev/null 2>&1; then
      base="$(conda info --base 2>/dev/null)"
    elif [[ -n "${CONDA_EXE:-}" ]]; then
      base="$(dirname "$(dirname "$CONDA_EXE")")"
    fi
    if [[ -n "$base" && -f "$base/etc/profile.d/conda.sh" ]]; then
      source "$base/etc/profile.d/conda.sh" && ok=1
      echo "[conda] sourced $base/etc/profile.d/conda.sh (derived)"
    fi
  fi

  # 4. Modules, last.
  if (( ! ok )); then
    for c in "${CONDA_MODULE:-}" Mamba Mamba/23.11.0-0 Miniconda3 Anaconda3 conda; do
      [[ -z "$c" ]] && continue
      if module load "$c" 2>/dev/null; then
        ok=1; echo "[conda] module load $c (last resort)"; break
      fi
    done
  fi

  (( had_u )) && set -u

  if (( ! ok )); then
    echo "[conda] FATAL: could not initialise conda." >&2
    echo "        Set CONDA_SH to conda.sh (find it: conda info --base)." >&2
    return 1
  fi

  conda activate "$env_name" || {
    echo "[conda] FATAL: 'conda activate $env_name' failed" >&2
    return 1
  }
  export PYTHONNOUSERSITE=1

  # Do not trust PATH. `conda activate` can report success while leaving a
  # different `python` first on PATH; the `ray` CLI still works (its shebang
  # names its own interpreter) but `python -c "import ray"` fails.
  if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "[conda] FATAL: CONDA_PREFIX unset after activate" >&2
    return 1
  fi
  export PYTHON_BIN="$CONDA_PREFIX/bin/python"
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "[conda] FATAL: no interpreter at $PYTHON_BIN" >&2
    ls -l "$CONDA_PREFIX/bin/" 2>/dev/null | grep -i python >&2 || true
    return 1
  fi

  echo "[conda] CONDA_PREFIX=$CONDA_PREFIX"
  echo "[conda] PYTHON_BIN=$PYTHON_BIN"
  echo "[conda] which python=$(command -v python || echo '<none>')"
  echo "[conda] which ray=$(command -v ray || echo '<none>')"

  if ! "$PYTHON_BIN" -c "import ray, gluonts, torch" 2>/dev/null; then
    echo "[conda] FATAL: $PYTHON_BIN cannot import ray/gluonts/torch" >&2
    "$PYTHON_BIN" -c "import ray" || true
    return 1
  fi
  echo "[conda] verified: ray/gluonts/torch import OK"
}
