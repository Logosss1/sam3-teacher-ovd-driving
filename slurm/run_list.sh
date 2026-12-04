#!/bin/bash
# 依次执行列表文件里的每一行命令；某一行失败不影响后面几行，最后汇总。
set +e
fail=0
while IFS= read -r cmd; do
  [[ -z "$cmd" || "$cmd" == \#* ]] && continue
  echo "===== $(date +%F\ %T) START: $cmd"
  bash -c "$cmd"; rc=$?
  echo "===== $(date +%F\ %T) END rc=$rc: $cmd"
  [[ $rc -ne 0 ]] && fail=$((fail+1))
done < "$1"
echo "===== 失败条数: $fail"
exit $fail
