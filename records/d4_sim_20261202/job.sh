#!/bin/bash
# d4_sim_20261202: smoke (D4) then the main run (D4 only; baseline = 5090 Q400B of lat_dict_sim_20261202), then analysis
J=/home/vision_3d/mcy/manifeel/data/outputs/d4_sim_20261202
st(){ echo "$(date '+%F %T') $*" >> $J/status.txt; }; P=/home/vision_3d/mcy/rdp_manifeel/rdp_venv/bin/python
trap 'touch $J/job.done' EXIT
cd $J; mkdir -p logs smoke eval; sha256sum -c frozen.sha256 > logs/hash.log 2>&1 || { st ABORT_FROZEN; exit 1; }
FREE=$(df -BG --output=avail $J | tail -1 | tr -dc 0-9); [ "$FREE" -ge 30 ] || { st "FAIL_DISK $FREE"; exit 1; }
[ $(ls /home/vision_3d/mcy/manifeel/data/outputs/lat_dict_sim_20261202/eval/Q400B_s*_c*/eval_log.json | wc -l) = 24 ] || { st ABORT_NO_BASELINE; exit 1; }
st START_SMOKE
ARMS="D4" bash run_usb.sh smoke
[ "$(cat STATUS_smoke_D4 2>/dev/null)" = OK ] && grep -q "\[d4\] switch mask" smoke/server_smoke_D4.log || { st ABORT_SMOKE; exit 1; }
st START
SEEDS="20260921 20260922 20260923" ARMS="D4" bash run_usb.sh eval; [ $? = 3 ] && { st HELD_CUDA_ERROR; exit 3; }
[ $(ls -d eval/D4_s*_c*/eval_log.json 2>/dev/null | wc -l) = 24 ] || { st INCOMPLETE; exit 1; }
grep -q "\[d4\] switch mask" eval/server_D4_s20260921_c76700.log || { st NO_D4_LINE; exit 1; }
$P analyze.py > logs/analyze.log 2>&1 && st ANALYZE_DONE || st "FAIL_ANALYZE $(tail -1 logs/analyze.log | cut -c1-300)"
