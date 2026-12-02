"""ctx_mode_20261202 SIM part (prereg.json). CPU."""
import json, numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, cohen_kappa_score
J = '/home/vision_3d/mcy/manifeel/data/outputs/lat_dict_sim_20261202/eval'; OUT = '/home/vision_3d/mcy/3dv_plan_selection/records/ctx_mode_20261202'
COH = [76700 + 25 * i for i in range(8)]; SEEDS = [20260921, 20260922, 20260923]; rng = np.random.default_rng(0); CZ, CS, CM, AZ, AS = [], [], [], [], []
for s in SEEDS:
    for c in COH:
        r = f'{J}/Q400B_s{s}_c{c}'; su = np.load(f'{r}/rollout_traj.npz')['success'].astype(bool); fl = np.load(f'{r}/initial_state.npz')['flip'].astype(bool)
        z = np.load(f'{J}/server_records_Q400B_s{s}_c{c}.npz'); st = z['step']; vs = list(z['verifier_step']); perm = z['evid_perm']; dist = z['dist']; cl = z['cand_latents']; pm = z['cand_plan_mean']
        for e in np.flatnonzero(fl):
            tend = int(np.flatnonzero(su[:, e])[0]) if su[:, e].any() else 10 ** 9
            for i in range(1, len(st)):
                if st[i] >= tend: break
                L = cl[i, :, e].astype(np.float32); sw = dist[i, :, e] > 1.0; AZ.append(L); AS.append(sw)
                if st[i] in vs and perm[vs.index(st[i]), e] > 0.5: CZ.append(L); CS.append(sw); CM.append(pm[i, :, e])
def study(Z, S, M=None):
    Z = np.concatenate(Z); S = np.concatenate(S); n_all = len(Z); i = rng.choice(len(Z), min(20000, len(Z)), replace=False); Z = Z[i]; S = S[i]; out = dict(candidates=int(n_all), switch_flag_share=round(float(S.mean()), 3), by_k={})
    best = None
    for k in range(2, 7):
        km = KMeans(k, n_init=10, random_state=0).fit(Z); lab = km.labels_; sil = float(silhouette_score(Z, lab, sample_size=5000, random_state=0)); kap = [float(cohen_kappa_score(lab == c, S)) for c in range(k)]; c = int(np.argmax(kap))
        out['by_k'][k] = dict(silhouette=round(sil, 3), best_kappa_with_switch_flag=round(kap[c], 3), flag_rate_in_it=round(float(S[lab == c].mean()), 3), its_share=round(float((lab == c).mean()), 3))
        if M is not None: mm = np.concatenate(M)[i]; out['by_k'][k]['mean_command_per_cluster'] = [[round(float(v), 3) for v in mm[lab == q].mean(0)] for q in range(k)]
        if best is None or sil > best[1]: best = (k, sil, kap[c])
    out['k_by_silhouette'] = best[0]; out['kappa_at_that_k'] = round(best[2], 3); return out
res = dict(study='ctx_mode_20261202 SIM', robot_command_sent=False, context=study(CZ, CS, CM), all_decisions=study(AZ, AS)); res['S1'] = bool(res['context']['kappa_at_that_k'] >= 0.60); res['verdict'] = 'SUPPORTED' if res['S1'] else 'NOT_SHOWN'
json.dump(res, open(OUT + '/result_sim.json', 'w'), indent=1); print(json.dumps(res))
