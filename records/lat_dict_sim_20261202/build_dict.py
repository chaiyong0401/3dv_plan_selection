"""lat_dict_sim_20261202: mode dictionary for the simulator keyed USB from the Q's own training data (BAL_400_d0: 16 collection runs, 400 episodes).
k-means on candidate latents (<= 60,000 points, seed 0, n_init 10), k = 2..12; k = the one with the largest Cohen kappa between the clusters of
consecutive executed plans while moving (hand moved >= 3 mm over the last 24 steps), before the first success (rule R_persist of lat_k_20261202)."""
import json, numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score
O = '/home/dyros-recruit/mcy_ws/manifeel/manifeel/data/outputs'; J = O + '/lat_dict_sim_20261202'; rng = np.random.default_rng(0)
m = json.load(open(O + '/usb_keyed_s13g_q_hf2_20261107/data/manifest.json'))['runs']; runs = [2, 3, 4, 17, 18, 20, 21, 23, 24, 27, 30, 32, 46, 51, 54, 62]
Z = []; PAIR = []
for r in m:
    if r['run_index'] not in runs: continue
    e = np.load(r['record']); t = np.load(r['run'] + '/rollout_traj.npz'); cl = e['cand_latents'].astype(np.float32); ch = e['chosen'].astype(int); step = e['step'].astype(int); suc = t['success'].astype(bool); ee = t['ee_pos']; T = len(ee)
    for n in range(cl.shape[2]):
        first = int(np.flatnonzero(suc[:, n])[0]) if suc[:, n].any() else 10 ** 6
        for k in range(len(step)):
            s = min(int(step[k]), T - 1)
            if s >= first: continue
            Z.append(cl[k, :, n])
            if k > 0 and s >= 24 and np.linalg.norm(ee[s, n] - ee[s - 24, n]) >= 0.003: PAIR.append((cl[k - 1, ch[k - 1, n], n], cl[k, ch[k, n], n]))
Z = np.concatenate(Z); fit = Z[rng.permutation(len(Z))[:60000]]; A = np.stack([p[0] for p in PAIR]); B = np.stack([p[1] for p in PAIR]); kap = {}; KM = {}
for k in range(2, 13): KM[k] = KMeans(k, n_init=10, random_state=0).fit(fit); kap[k] = round(float(cohen_kappa_score(KM[k].predict(A), KM[k].predict(B))), 4)
kb = max(kap, key=kap.get); np.savez(J + '/dict.npz', centroids=KM[kb].cluster_centers_.astype(np.float32))
out = dict(runs=runs, candidates=int(len(Z)), moving_pairs=int(len(PAIR)), kappa_by_k=kap, k=int(kb), cluster_share=[round(float(x), 3) for x in np.bincount(KM[kb].predict(fit), minlength=kb) / len(fit)]); json.dump(out, open(J + '/dict_build.json', 'w'), indent=1); print(json.dumps(out))
