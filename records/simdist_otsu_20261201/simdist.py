"""Request from the 5090 (records/simrule_calib_20261201): the same Otsu rule (rollout_data.rule, log scale) on the
SIMULATION candidate-distance pool, and the share of candidates the simulation rule (dist > 1.0) blocks.
Data: USB, current system arm Q400B, 3 seeds x 8 cohorts x 25 envs = 600 episodes (evq_20261117 seed 21, b2_20261117
seeds 22, 23). Pool as on the 5090: refreshes with history and step >= 36, before the episode is done. CPU, exploratory."""
import glob, json, sys
import numpy as np
sys.path.insert(0, '/home/dyros-recruit/mcy_ws/real_ms_4070/code_5090_20261123/realrobot'); from rollout_data import rule
M = '/home/dyros-recruit/mcy_ws/manifeel/manifeel/data/outputs/'
files = sorted(glob.glob(M + 'evq_20261117/eval/server_records_Q400B_s20260921_c*.npz') + glob.glob(M + 'b2_20261117/eval/server_records_Q400B_s2026092[23]_c*.npz'))
pool, stuck_pool, all16, any_sw, nref, per_seed = [], [], 0, 0, 0, {}
for f in files:
    e = np.load(f); step = e['step']; d = e['dist'].astype(np.float64).transpose(0, 2, 1)          # (T, env, 16)
    done = np.zeros(d.shape[:2], bool); vs = list(e['verifier_step']); dn = np.maximum.accumulate(e['evid_done'] > 0.5, axis=0)
    for i, s in enumerate(step):
        if s in vs: done[i] = dn[vs.index(s)]
        elif i: done[i] = done[i - 1]
    m = (e['has_history'] & (step >= 36))[:, None] & ~done; x = d[m]                               # (rows, 16)
    pool.append(x.ravel()); stuck_pool.append(d[m & e['stuck']].ravel()); nref += len(x); all16 += int((x > 1.0).all(1).sum()); any_sw += int((x > 1.0).any(1).sum())
    per_seed.setdefault(f.split('_s')[-1][:8], []).append(x.ravel())
p = np.concatenate(pool); r = rule(p); sp = np.concatenate(stuck_pool)
out = dict(files=len(files), refresh_rows=nref, candidates=len(p), rule=r, quantiles={q: round(float(np.percentile(p, q)), 3) for q in (10, 25, 50, 75, 90, 95, 99)},
           share_blocked_theta_1_0=round(float((p > 1.0).mean()), 4), share_blocked_at_th_log=round(float((p > r['th_log']).mean()), 4), share_blocked_at_th_linear=round(float((p > r['th_linear']).mean()), 4),
           refreshes_with_a_blocked_candidate=round(any_sw / nref, 4), refreshes_all_16_blocked=round(all16 / nref, 4),
           stalled_rows=dict(candidates=len(sp), share_blocked_theta_1_0=round(float((sp > 1.0).mean()), 4), median=round(float(np.median(sp)), 3)),
           per_seed={k: rule(np.concatenate(v)) for k, v in per_seed.items()}, robot_command_sent=False)
json.dump(out, open('result.json', 'w'), indent=1); print(json.dumps(out, indent=1))
