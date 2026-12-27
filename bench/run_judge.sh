#!/bin/bash
# The whole F1 job in the background: serve the judge, judge every clip, write the table, stop the server.
#   bash bench/run_judge.sh start [arguments of `python -m bench.local_judge judge`, e.g. --runs 1 2 3]
#   bash bench/run_judge.sh log
# EVAL_PY: the python that runs bench.local_judge (default: python). See bench/serve_judge.sh for the server's settings.
# It can be stopped and started again: finished systems are skipped. KEEP_SERVER=1 leaves the server up at the end.
cd "$(dirname "$0")/.." || exit 1
PY=${EVAL_PY:-python}; W=${JUDGE_WORK:-$PWD/judge_server}; mkdir -p "$W"
case "$1" in
start) shift; setsid nohup bash "$0" job "$@" > "$W/run.log" 2>&1 < /dev/null & echo "$!" > "$W/run.pid"; echo "started, pid $!, log $W/run.log";;
job) shift; bash bench/serve_judge.sh start; ok=
  for _ in $(seq 20); do bash bench/serve_judge.sh wait 45; r=$?; [ $r = 0 ] && { ok=1; break; }; [ $r = 1 ] && break; done
  [ $ok ] || { echo "FAILED: the server did not come up"; exit 1; }
  for try in 1 2; do "$PY" -m bench.local_judge judge "$@" && break; echo "some clips failed (try $try)"; done
  for j in $(ls -d out*/nvv_pred/qwen3-omni-* | xargs -n1 basename | sort -u); do  # one table per order of prompt and clip
    "$PY" -m bench.local_judge table --judge "$j" --write "$W/f1_$j.md" > /dev/null && echo "table: $W/f1_$j.md"; done
  [ "$KEEP_SERVER" ] || bash bench/serve_judge.sh stop; echo FINISHED;;
log) tail -"${2:-5}" "$W/run.log";;
*) echo "usage: $0 start|log"; exit 2;;
esac
