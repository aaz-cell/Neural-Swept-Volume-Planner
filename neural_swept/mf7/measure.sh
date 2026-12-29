set -eu
measure(){
 "$P" -u "$F/online7.py" "$@"
}
measure main ID:500 hard:300
measure fair ID:100 hard:100
measure seeds ID:500 hard:300
measure ood Shape:100 Length:100 Density:100 Topology:100 Conflict:100 Combined:100
measure budgets clock:100
WORKERS=1 measure confirm confirm:120
measure strong ID:500 hard:300
