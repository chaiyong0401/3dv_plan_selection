"""mode_seq_20261202 SIM part (prereg.json). CPU."""
import json, numpy as np
from sklearn.cluster import KMeans
J = '/home/vision_3d/mcy/manifeel/data/outputs/lat_dict_sim_20261202/eval'; OUT = '/home/vision_3d/mcy/3dv_plan_selection/records/mode_seq_20261202'; COH = [76700 + 25 * i for i in range(8)]
def load(seed):
    EV = []; CZ = []; CM = []
    for c in COH:
        r = f'{J}/Q400B_s{seed}_c{c}'; su = np.load(f'{r}/rollout_traj.npz')['success'].astype(bool); fl = np.load(f'{r}/initial_state.npz')['flip'].astype(bool)
        z = np.load(f'{J}/server_records_Q400B_s{seed}_c{c}.npz'); st = z['step']; vs = list(z['verifier_step']); perm = z['evid_perm']; dist = z['dist']; cl = z['cand_latents']; pm = z['cand_plan_mean']; ch = z['chosen'].astype(int)
        for e in np.flatnonzero(fl):
            ok = bool(su[:, e].any()); tend = int(np.flatnonzero(su[:, e])[0]) if ok else 10 ** 9; ex = []
            for i in range(1, len(st)):
                if st[i] >= tend: break
                if st[i] in vs and perm[vs.index(st[i]), e] > 0.5:
                    L = cl[i, :, e].astype(np.float32); CZ.append(L); CM.append(pm[i, :, e]); k = ch[i, e]
                    if dist[i, k, e] > 1.0: ex.append(dict(z=L[k], cand=L, sw=dist[i, :, e] > 1.0, ins=bool(ok and tend - st[i] <= 150), ok=ok))
            for n, x in enumerate(ex): x['last'] = bool(n == len(ex) - 1 and x['ok'])
            EV += ex
    return EV, np.concatenate(CZ), np.concatenate(CM)
_, Z0, M0 = load(20260921); km = KMeans(3, n_init=10, random_state=0).fit(Z0); lab = km.labels_; big = int(np.argmax(np.bincount(lab)))
res = dict(study='mode_seq_20261202 SIM', robot_command_sent=False, clusters=[dict(share=round(float((lab == q).mean()), 3), mean_rotation_command=round(float(M0[lab == q, 5].mean()), 3), mean_command=[round(float(v), 3) for v in M0[lab == q].mean(0)], is_N=bool(q == big)) for q in range(3)])
EV = load(20260922)[0] + load(20260923)[0]; rot = np.array([km.predict(x['z'][None])[0] != big for x in EV]); ins = np.array([x['ins'] for x in EV]); last = np.array([x['last'] for x in EV])
av = [bool(((km.predict(x['cand']) != big) & x['sw']).any()) for x, r in zip(EV, rot) if not r]
res['exits'] = dict(n=len(EV), chosen_ROT=int(rot.sum()), chosen_N=int((~rot).sum()), ins150_ROT=round(float(ins[rot].mean()), 3), ins150_N=round(float(ins[~rot].mean()), 3), last_and_success_ROT=round(float(last[rot].mean()), 3), last_and_success_N=round(float(last[~rot].mean()), 3), ROT_candidate_present_when_N_chosen=round(float(np.mean(av)), 3))
res['T1'] = bool(res['exits']['ins150_ROT'] - res['exits']['ins150_N'] >= 0.10); res['verdict'] = 'SUPPORTED' if res['T1'] else 'NOT_SHOWN'
json.dump(res, open(OUT + '/result_sim.json', 'w'), indent=1); print(json.dumps(res))
