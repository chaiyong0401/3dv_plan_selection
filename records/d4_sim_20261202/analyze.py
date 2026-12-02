"""d4_sim_20261202: D4 vs Q400B (5090 run of lat_dict_sim_20261202), seeds 21-23, 600 paired episodes (prereg.json)."""
import json, numpy as np
O = '/home/vision_3d/mcy/manifeel/data/outputs'; J = f'{O}/d4_sim_20261202'; B0 = f'{O}/lat_dict_sim_20261202'; COH = [76700 + 25 * i for i in range(8)]; SEEDS = [20260921, 20260922, 20260923]; rng = np.random.default_rng(0)
def root(arm): return f'{J}/eval' if arm == 'D4' else f'{B0}/eval'
def load(arm):
    OK, TT, FL, SD, SUP, DSW, OSW = [], [], [], [], [], [], []
    for s in SEEDS:
        for c in COH:
            r = f'{root(arm)}/{arm}_s{s}_c{c}'; d = np.load(f'{r}/rollout_traj.npz'); su = d['success'].astype(bool); fl = np.load(f'{r}/initial_state.npz')['flip'].astype(bool)
            for e in range(su.shape[1]): ok = bool(su[:, e].any()); OK.append(ok); TT.append(int(np.flatnonzero(su[:, e])[0]) if ok else -1); FL.append(bool(fl[e])); SD.append(s)
            z = np.load(f'{root(arm)}/server_records_{arm}_s{s}_c{c}.npz'); SUP.append(float(z['evid_sup'].mean())); pr = z['plan_raw'].astype(np.float64)[:, :, :, :12].mean(3); ch = z['chosen'].astype(int)   # (R, k, N, 6)
            prev = np.take_along_axis(pr[:-1], ch[:-1][:, None, :, None], 1)[:, 0]; u = prev / np.maximum(np.linalg.norm(prev, axis=-1, keepdims=True), 1e-6)   # (R-1, N, 6)
            DSW.append(float((-(pr[1:] * u[:, None]).sum(-1) > 0.03).mean())); OSW.append(float((z['dist'][1:] > 1.0).mean()))
    return dict(ok=np.array(OK, float), t=np.array(TT, float), fl=np.array(FL), sd=np.array(SD), evid_sup=round(float(np.mean(SUP)), 4), flagged_by_d4=round(float(np.mean(DSW)), 4), flagged_by_distance=round(float(np.mean(OSW)), 4))
def ci(x):
    I = rng.integers(0, len(x), (4000, len(x))); m = x[I].mean(1); return [round(float(x.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]
def arm(D, m=None):
    m = np.ones(len(D['ok']), bool) if m is None else m; s = D['ok'][m] > 0
    return dict(n=int(m.sum()), success=int(s.sum()), success_rate=round(float(s.mean()), 4), time_success_only_s=round(float(D['t'][m][s].mean() / 15), 2) if s.any() else None)
A = load('D4'); B = load('Q400B'); assert (A['fl'] == B['fl']).all() and (A['sd'] == B['sd']).all()
both = (A['ok'] > 0) & (B['ok'] > 0); ds = ci(A['ok'] - B['ok']); dt = ci((A['t'] - B['t'])[both] / 15); base = float(B['t'][both].mean() / 15); lim = 0.10 * base
nw = bool(ds[1] >= -0.05 and dt[2] <= lim); better = bool(nw and (ds[1] > 0 or dt[2] < 0)); worse = bool(ds[2] < 0 or dt[1] > lim)
res = dict(study='d4_sim_20261202', computer='5090', robot_command_sent=False, D4=arm(A), Q400B=arm(B), per_seed={str(s): dict(D4=arm(A, A['sd'] == s), Q400B=arm(B, B['sd'] == s)) for s in SEEDS},
           flip=dict(D4=arm(A, A['fl']), Q400B=arm(B, B['fl'])), nonflip=dict(D4=arm(A, ~A['fl']), Q400B=arm(B, ~B['fl'])), success_D4_minus_Q400B=ds, both_success_episodes=int(both.sum()),
           time_both_success_s=dict(D4=round(float(A['t'][both].mean() / 15), 2), Q400B=round(base, 2), diff=dt, limit_10pct=round(lim, 2)),
           mask=dict(D4={k: A[k] for k in ('evid_sup', 'flagged_by_d4', 'flagged_by_distance')}, Q400B={k: B[k] for k in ('evid_sup', 'flagged_by_d4', 'flagged_by_distance')}),
           verdict='BETTER' if better else ('NOT_WORSE' if nw else ('WORSE' if worse else 'INCONCLUSIVE')))
json.dump(res, open(f'{J}/summary.json', 'w'), indent=1); print(json.dumps(res))
