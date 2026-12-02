#!/bin/bash
cd ~/mcy/3dv_plan_selection/records/ctx_mode_20261202
P=~/mcy/rdp_manifeel/rdp_venv/bin/python
$P ctx_sim.py > run_sim.log 2>&1; echo "sim exit=$?" > status.txt
cd ~/mcy/reactive_diffusion_policy && $P ~/mcy/3dv_plan_selection/records/ctx_mode_20261202/ctx_real.py > ~/mcy/3dv_plan_selection/records/ctx_mode_20261202/run_real.log 2>&1; echo "real exit=$?" >> ~/mcy/3dv_plan_selection/records/ctx_mode_20261202/status.txt
touch ~/mcy/3dv_plan_selection/records/ctx_mode_20261202/DONE
