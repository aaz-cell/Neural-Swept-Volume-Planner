set -e
for set in train:2000 val:300 hard:300 ID:500; do
 "$P" -u "$F/oracle7.py" "${set%:*}" "${set#*:}" 3 0
done
