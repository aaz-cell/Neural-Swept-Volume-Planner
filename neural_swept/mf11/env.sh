# Source from the repository root. Do not let legacy modules write MF10 results.
F=neural_swept/mf11
O=${MF11_OUT:-results/mf11}
P=${P:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MF11_OUT="$O" MF9_OUT="$O/compat" MF10_MODEL="$PWD/models/mf10" MF9_MODEL="$PWD/models/mf9"
export MF10_DATA="${MF10_DATA:-$PWD/results/mf10/raw}" MPLCONFIGDIR="$O/mpl"
export PYTHONPATH="$PWD/$F:$(printf "$PWD/neural_swept/mf%s:" {10..2})$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mkdir -p "$O"/{compat,logs,mpl}
