#!/usr/bin/env bash
# Usage from any location. Source and read-only assets must reside in separate trees.
set -eo pipefail
cd "$(dirname "$0")/../.."
source neural_swept/mf13/env.sh
set -u
D=neural_swept/mf13
OUT=results/mf13
mkdir -p "$OUT"/{freeze,logs}
if [[ "$(realpath "$MF13_BASE")" == "$PWD" ]]; then echo "use a separate worktree" >&2; exit 2; fi
run13() { local prog=$1; shift; "$P" -u "$D/$prog.py" "$@"; }
batch13() {
    local batches=("$OUT"/runs/"$1"/*/complete)
    [[ ${#batches[@]} == 1 && -f ${batches[0]} ]] || { echo "expected exactly one sealed batch: $1" >&2; return 1; }
    dirname "${batches[0]}"
}
mf13_stage() {
    local stage=$1; shift
    local job dir
    case "$stage" in
    freeze) run13 freeze13 freeze ;;
    freeze-check)
        run13 freeze13 check
        if [[ -s "$OUT/protocol.json" ]]; then
            ( cd "$OUT"; sha256sum -c protocol.sha256 )
            run13 reproduce13 lock
        fi
        if [[ -s "$OUT/inputs/inputs.sha256" ]]; then sha256sum -c "$OUT/inputs/inputs.sha256"; fi
        (cd "$MF13_BASE"; "$P" -IB neural_swept/mf12/freeze12.py verify; git status --short --branch) ;;
    build) run13 smooth13 build ;;
    inputs) run13 generate13 dev confirm unseen ;;
    smoke)
        run13 freeze13 check
        mf13_stage inputs
        "$P" -m unittest -v test_serial13 test_audit13 test_smooth13 test_inputs13 test_retime13 test_clock13 ;;
    baseline|serial)
        run13 bench13
        dir=$(batch13 first)
        run13 first13 "$dir"
        run13 verify13 "$dir" ;;
    schedule)
        run13 schedule13
        run13 decision13
        run13 verify13 "$(batch13 fixed)" "$(batch13 compare)" ;;
    quality) run13 develop13 ;;
    lock) run13 formal13 lock ;;
    confirm|benchmark) run13 formal13 "$@" ;;
    replay) run13 reproduce13 "$@" ;;
    clock) taskset -c 5 "$P" "$D/ablate_clock13.py" "$(batch13 primary)" "$(batch13 first)" ;;
    retime) run13 timing13 ;;
    switchback) run13 switchback13 "$@" ;;
    diagnose) run13 diagnose13 ;;
    audit)
        if (($#)); then
            for job in "$@"; do
                if [[ "$job" == switchback ]]; then run13 switchback13 audit
                else dir=$(batch13 "$job"); run13 verify13 "$dir"; fi
            done
        else
            for job in "$OUT"/runs/*/*/complete; do
                if [[ "$job" == "$OUT"/runs/switchback/*/complete ]]; then run13 switchback13 audit
                else run13 verify13 "$(dirname "$job")"; fi
            done
        fi ;;
    cases) run13 cases13 "$(batch13 primary)" ;;
    report)
        run13 tables13
        run13 plot13 "$OUT/tables" "$OUT/figures"
        mf13_stage cases
        run13 publish13 ;;
    resume)
        for job in freeze build smoke serial schedule quality lock confirm clock retime switchback diagnose report freeze-check; do
            echo "== $job =="
            mf13_stage "$job"
        done ;;
    *) echo 'mf13.sh freeze | freeze-check | build | inputs | smoke | baseline | serial | schedule | quality | lock | confirm [primary external curve] | replay | clock | retime | switchback | diagnose | audit [batch...] | cases | report | resume' >&2; exit 2 ;;
    esac
}
mf13_stage "$@"
