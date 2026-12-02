#!/bin/bash
# lat_dict_sim_20261202 AMEND2: both arms on the 5090
J=/home/vision_3d/mcy/manifeel/data/outputs/lat_dict_sim_20261202
st(){ echo "$(date '+%F %T') $*" >> $J/status.txt; }; P=/home/vision_3d/mcy/rdp_manifeel/rdp_venv/bin/python
trap 'touch $J/job.done' EXIT
cd $J; sha256sum -c frozen_5090.sha256 > logs/hash.log 2>&1 || { st ABORT_FROZEN; exit 1; }
[ "$(cat STATUS_smoke_DICT 2>/dev/null)" = OK ] && [ "$(cat STATUS_smoke_Q400B 2>/dev/null)" = OK ] || { st ABORT_NO_SMOKE; exit 1; }
FREE=$(df -BG --output=avail $J | tail -1 | tr -dc 0-9); [ "$FREE" -ge 30 ] || { st "FAIL_DISK $FREE"; exit 1; }
st START
SEEDS="20260921 20260922 20260923" ARMS="Q400B DICT" bash run_usb_5090.sh eval; [ $? = 3 ] && { st HELD_CUDA_ERROR; exit 3; }
[ $(ls -d eval/DICT_s*_c*/eval_log.json eval/Q400B_s*_c*/eval_log.json 2>/dev/null | wc -l) = 48 ] || { st INCOMPLETE; exit 1; }
grep -q "\[dict\] centroids" eval/server_DICT_s20260921_c76700.log || { st NO_DICT_LINE; exit 1; }
grep -q "\[dict\] centroids" eval/server_Q400B_s20260921_c76700.log && { st DICT_LINE_IN_BASELINE; exit 1; }
$P analyze_5090.py > logs/analyze.log 2>&1 && st ANALYZE_DONE || st "FAIL_ANALYZE $(tail -1 logs/analyze.log | cut -c1-300)"
