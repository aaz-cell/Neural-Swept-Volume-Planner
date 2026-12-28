#!/bin/bash
set -eu
pids=()
for key in A B C D E;do
 "$P" neural_swept/mf4/time_net.py "$key" 45 &
 pids+=($!)
done
for i in "${pids[@]}"; do wait "$i";done
