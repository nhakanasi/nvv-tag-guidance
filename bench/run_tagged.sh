#!/bin/bash
# The runs behind Table 1 for one model, one after another on one GPU. Resumes: finished clips are skipped.
#   PY=<env>/bin/python CKPT=<checkpoint folder> bash bench/run_tagged.sh ming|chatterbox check|test|full
set -e; cd "$(dirname "$0")/.."; M=${1:?ming or chatterbox}; W=${2:?check, test or full}; : "${PY:?}" "${CKPT:?}"
export PYTHONPATH=src:. CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CHATTERBOX_REPO=$PWD/third_party/chatterbox MING_REPO=$PWD/third_party/Ming-3.0-tts CHATTERBOX_CKPT=$CKPT MING_CKPT=$CKPT
go(){ "$PY" -m bench.run_tagged --model "$M" "$@"; }
case $W in
check) mkdir -p out_test; "$PY" -m bench.run_tagged --model "$M" --check "out_test/heads_$M.json" --per_type $([ "$M" = ming ] && echo 2 || echo 4);;  # must print PARITY OK
test) go --lang en_dev --per_type 1 --settings base p2 e2 p2e2 --out out_test;;
full) for x in out:0:en out_s1:1:en out_s2:2:en out_t2:0:en_t2; do IFS=: read -r o s l <<< "$x"; go --lang "$l" --seed "$s" --settings base p2 e2 p2e2 --out "$o"; done
  go --lang en_t2 --seed 1 --settings base --out out_t2_s1   # second native clip for best-of-2; Track 2 needs bench/make_track2.py
  if [ "$M" = ming ]; then go --lang en --seed 0 --settings base --cfg_value 4 --suffix _cfg4 --out out; go --lang en_t2 --seed 0 --settings base --cfg_value 4 --suffix _cfg4 --out out_t2; fi;;
*) echo "check, test or full"; exit 1;;
esac
