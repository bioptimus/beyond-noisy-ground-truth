#!/bin/bash
# usage: run_groups.sh SCRIPT "SID SID" "SID" ... ; one worker per quoted group
S=$1; shift; w=0
for g in "$@"; do python3 -u $S $g > /tmp/grp_$w.log 2>&1 & w=$((w+1)); done
wait
grep -hv Warn /tmp/grp_*.log | grep -E "^\["
