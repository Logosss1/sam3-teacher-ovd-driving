#!/bin/bash
# run each line of the list file in order; a failed line does not stop the rest; summary at the end.
set +e
fail=0
while IFS= read -r cmd; do
  [[ -z "$cmd" || "$cmd" == \#* ]] && continue
  echo "===== $(date +%F\ %T) START: $cmd"
  bash -c "$cmd"; rc=$?
  echo "===== $(date +%F\ %T) END rc=$rc: $cmd"
  [[ $rc -ne 0 ]] && fail=$((fail+1))
done < "$1"
echo "===== failed: $fail"
exit $fail
