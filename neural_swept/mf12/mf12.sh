#!/usr/bin/env bash
# All runs stay local. No ROS nodes are started except by the explicit native subcommand.
set -eo pipefail
cd "$(dirname "$0")/../.."
F=neural_swept/mf12
R=results/mf12
base=602e6b693749c4eb253996a768fe1fb641fd1ed6
pin_i=f18fd9104c8126adfb07878f4a719fad9d63d4c3
pin_r=1e8e901c232b638723e464ee10733dcc5a27b278
action=${1:-help}
shift || true
export PYTHONDONTWRITEBYTECODE=1
case "$action" in
    freeze)
        if test -s "$R/frozen/$base/seal.json"; then
            exec bash "$F/mf12.sh" freeze-check
        fi
        test "$(git rev-parse HEAD)" = "$base"
        if git show-ref --verify --quiet refs/tags/mf11-frozen-602e6b6; then
            test "$(git rev-parse mf11-frozen-602e6b6^{commit})" = "$base"
        else
            git tag mf11-frozen-602e6b6 "$base"
        fi
        python3 -IBu "$F/freeze12.py" create
        mkdir -p "$R/freeze"
        cp -pn "$R/frozen/$base"/*.{csv,json,tsv,txt} "$R/freeze/"
        exit 0;;
    freeze-check)
        test "$(git rev-parse mf11-frozen-602e6b6^{commit})" = "$base"
        git diff --exit-code "$base" -- neural_swept/mf11 models/mf11 results/mf11 'docs/mf11*'
        cmp "$R/frozen/$base/seal.json" "$R/freeze/seal.json"
        mkdir -p "$R/logs"
        python3 -IBu "$F/freeze12.py" verify | tee "$R/logs/seal-verify.tmp"
        mv "$R/logs/seal-verify.tmp" "$R/logs/seal-final.log"
        exit 0;;
    package)
        exec python3 -IB "$F/package12.py";;
    help|--help|-h)
        echo 'mf12.sh {freeze|freeze-check|build|native|replay|smoke|benchmark|geometry|hybrid|mechanism|external|confirm|audit|report|package|resume}'
        exit 0;;
esac
test -s "$R/frozen/$base/seal.json" || { echo "Missing MF11 seal"; exit 1; }
mkdir -p "$R/logs" "$R/vendor"
case "$action" in
    build)
        checkout_pin() {
            local target="$R/vendor/$1"
            if [[ ! -d "$target/.git" ]]; then
                git clone --no-checkout "https://github.com/ZJU-FAST-Lab/$2.git" "$target"
                git -C "$target" checkout --detach "$3"
            fi
            test "$(git -C "$target" rev-parse HEAD)" = "$3"
            test -z "$(git -C "$target" status --porcelain)"
        }
        checkout_pin implicit Implicit-SVSDF-Planner "$pin_i"
        checkout_pin realtime Real-Time-SVSDF-Planner "$pin_r"
        if [[ ! -f "$R/implicit/libmf12_lmbm.so" || ! -f "$R/implicit/libmf12_implicit.so" || ! -f "$R/implicit/ws/devel/setup.bash" ]]; then
            bash "$F/implicit/build.sh"
        fi
        test -s "$R/realtime/binaries.sha256" || bash "$F/realtime/build_native.sh"
        for part in query lbfgs; do
            lib=lbfgs
            if [[ "$part" == query ]]; then lib=realtime; fi
            test -s "$R/realtime/libmf12_$lib.so" || bash "$F/realtime/build_$part.sh"
        done
        sha256sum "$R"/{implicit,realtime}/libmf12_*.so
        exit 0;;
    native)
        bash "$F/implicit/native.sh" --tag "native_$(date +%s)" --scene sdTunnel
        exec bash "$F/realtime/launch_native.sh";;
    replay) exec bash "$F/replay/reproduce.sh" "${1:-original}";;
    resume)
        for cmd in build replay smoke benchmark geometry hybrid mechanism external confirm audit report freeze-check package; do
            bash "$F/mf12.sh" "$cmd"
        done
        exit 0;;
esac
source "$F/replay/env.sh"
F=neural_swept/mf12
P="$MF12_REPLAY_PYTHON"
export PYTHONPATH="$PWD/$F:$PYTHONPATH"
current_batch() {
    "$P" -c 'import run12,sys; print(run12.lock(sys.argv[1]))' "$1" | tail -1
}
case "$action" in
    smoke)
        "$P" "$F/tasks12.py" pilot original hard
        taskset -c 7 "$P" "$F/test12.py"
        test -s "$R/smoke/overhead.csv" || taskset -c 8 "$P" "$F/cost12.py"
        "$P" "$F/run12.py" benchmark pilot 35 1 3;;
    benchmark|hybrid)
        if [[ "$action" == hybrid && ! -s "$R/oracle/decision.json" ]]; then
            taskset -c 7 "$P" "$F/oracle12.py"
        fi
        if [[ "$action" == hybrid && ! -s "$R/oracle/one_sided.csv" ]]; then
            taskset -c 8 "$P" "$F/sensitivity12.py"
        fi
        "$P" "$F/run12.py" "$action" "${1:-original,hard}" "${2:-35,10,20,50,100,0}" "${3:-3}" 32;;
    geometry) "$P" "$F/geometry12.py" "$(current_batch benchmark)";;
    mechanism) "$P" "$F/mechanism12.py";;
    external)
        "$P" "$F/replay/prepare_external12.py"
        "$P" "$F/transfer12.py" | tee "$R/logs/transfer.log"
        ext=$(awk '/^external batch /{print $3}' "$R/logs/transfer.log" | tail -1)
        test -n "$ext"
        "$P" "$F/transfer_audit12.py" "$ext";;
    confirm)
        test -s "$R/replay/fresh/wc3/lock.json" || bash "$F/replay/fresh.sh"
        "$P" "$F/confirm12.py" | tee "$R/logs/confirm.log"
        while read -r data; do
            "$P" "$F/transfer_audit12.py" "$data"
        done < <(awk '/^wc3 (hybrid|benchmark) /{print $3}' "$R/logs/confirm.log" | sort -u);;
    audit|report)
        B=$(current_batch benchmark)
        H=$(current_batch hybrid)
        if [[ "$action" == audit ]]; then
            "$P" "$F/audit12.py" "$B" "$H"
        else
            "$P" "$F/report12.py" "$B" "$H"
            "$P" "$F/figures12.py" "${B/runs/tables}" "${H/runs/tables}"
            "$P" "$F/evidence12.py" "$B" "$H"
        fi;;
    *) echo "Unknown MF12 action $action" >&2; exit 2;;
esac
