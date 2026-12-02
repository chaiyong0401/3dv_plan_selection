"""exit_mem_20261202 (prereg.json): do failures repeat the same exit in latent space? offline, CPU."""
import json, numpy as np
J = '/home/vision_3d/mcy/manifeel/data/outputs/lat_dict_sim_20261202/eval'; OUT = '/home/vision_3d/mcy/3dv_plan_selection/records/exit_mem_20261202'
COH = [76700 + 25 * i for i in range(8)]; SEEDS = [20260921, 20260922, 20260923]
def episodes(arm):
    E = []
    for s in SEEDS:
        for c in COH:
            r = f'{J}/{arm}_s{s}_c{c}'; su = np.load(f'{r}/rollout_traj.npz')['success'].astype(bool); fl = np.load(f'{r}/initial_state.npz')['flip'].astype(bool)
            z = np.load(f'{J}/server_records_{arm}_s{s}_c{c}.npz'); st = z['step']; vs = list(z['verifier_step']); perm = z['evid_perm']; ch = z['chosen'].astype(int); dist = z['dist']; cl = z['cand_latents']
            for e in range(su.shape[1]):
                ok = bool(su[:, e].any()); tend = int(np.flatnonzero(su[:, e])[0]) if ok else 10 ** 9; rows = []
                for i in range(len(st)):
                    if st[i] >= tend: break
                    op = bool(perm[vs.index(st[i]), e] > 0.5) if st[i] in vs else False; k = ch[i, e]; L = cl[i, :, e].astype(np.float32)
                    rows.append(dict(open=op, sw=bool(dist[i, k, e] > 1.0), z=L[k], cand=L, cand_sw=dist[i, :, e] > 1.0))
                E.append(dict(ok=ok, flip=bool(fl[e]), rows=rows))
    return E
def tau_of(E):
    d = [float(np.linalg.norm(b['z'] - a['z'])) for x in E if x['ok'] for a, b in zip(x['rows'][:-1], x['rows'][1:]) if not b['open'] and not b['sw']]
    return float(np.percentile(d, 90)), len(d), float(np.median(d))
def auc(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return None if len(a) == 0 or len(b) == 0 else round(float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b))), 3)
def stats(E, tau):
    R = {}
    for name, sel in (('fail', [x for x in E if not x['ok']]), ('succ', [x for x in E if x['ok']])):
        nex = []; pd = []; rep_has_novel = []; ev = []
        for x in sel:
            ex = [i for i, r in enumerate(x['rows']) if r['open'] and r['sw']]; nex.append(len(ex))
            for n in range(1, len(ex)):
                r = x['rows'][ex[n]]; prev = np.stack([x['rows'][j]['z'] for j in ex[:n]]); d1 = float(np.linalg.norm(r['z'] - prev[-1])); pd.append(d1)
                dm = np.linalg.norm(r['cand'][:, None] - prev[None], axis=-1).min(1); novel_exists = bool((r['cand_sw'] & (dm >= tau)).any())
                if d1 < tau: rep_has_novel.append(novel_exists)
                chosen_novel = bool(np.linalg.norm(r['z'] - prev, axis=-1).min() >= tau); ev.append((chosen_novel, bool(n == len(ex) - 1 and x['ok']), novel_exists))
        nex = np.array(nex); pd = np.array(pd)
        R[name] = dict(episodes=len(sel), exits_0=int((nex == 0).sum()), exits_1=int((nex == 1).sum()), exits_2plus=int((nex >= 2).sum()), exits_median=float(np.median(nex)) if len(nex) else None, pairs=int(len(pd)),
                       repeat_share=round(float((pd < tau).mean()), 3) if len(pd) else None, pair_dist_median=round(float(np.median(pd)), 3) if len(pd) else None,
                       repeat_pairs=int((pd < tau).sum()), novel_candidate_existed_at_repeat=round(float(np.mean(rep_has_novel)), 3) if rep_has_novel else None, _pd=pd, _ev=ev)
    ev = R['fail']['_ev'] + R['succ']['_ev']; nov = [w for c, w, _ in ev if c]; rep = [w for c, w, _ in ev if not c]
    R['later_exits'] = dict(n=len(ev), chosen_novel=len(nov), chosen_repeat=len(rep), worked_when_novel=round(float(np.mean(nov)), 3) if nov else None, worked_when_repeat=round(float(np.mean(rep)), 3) if rep else None,
                            novel_candidate_existed=round(float(np.mean([h for _, _, h in ev])), 3) if ev else None)
    R['auc_pair_dist_fail_vs_succ'] = auc(R['fail'].pop('_pd'), R['succ'].pop('_pd')); R['fail'].pop('_ev'); R['succ'].pop('_ev'); return R
E = episodes('Q400B'); tau, nt, med = tau_of(E); res = dict(study='exit_mem_20261202', robot_command_sent=False, tau=round(tau, 3), tau_pairs=nt, continuation_dist_median=round(med, 3))
res['Q400B_flip'] = F = stats([x for x in E if x['flip']], tau); res['Q400B_all'] = stats(E, tau); res['Q400B_nonflip'] = stats([x for x in E if not x['flip']], tau)
D = episodes('DICT'); res['DICT_flip_secondary'] = stats([x for x in D if x['flip']], tau)
f, s = F['fail'], F['succ']; P1 = bool(f['repeat_share'] is not None and f['repeat_share'] >= 0.30 and f['repeat_share'] >= 1.5 * (s['repeat_share'] or 0)); P2 = bool((f['novel_candidate_existed_at_repeat'] or 0) >= 0.50)
L = F['later_exits']; P3 = bool(L['worked_when_novel'] is not None and L['worked_when_repeat'] is not None and L['worked_when_novel'] - L['worked_when_repeat'] >= 0.10)
res['verdict'] = dict(P1=P1, P2=P2, P3_secondary=P3, coverage_2plus=round(f['exits_2plus'] / max(f['episodes'], 1), 3), verdict='SUPPORTED' if P1 and P2 else 'NOT_SHOWN')
json.dump(res, open(OUT + '/result.json', 'w'), indent=1); print(json.dumps(res))
