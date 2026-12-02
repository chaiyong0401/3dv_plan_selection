"""lat_opp_20261202 (prereg.json). CPU only. Latent-relative switch definition: OPP / FAR4 with the previous chosen plan as the reference."""
import glob, json, os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = dict(study='lat_opp_20261202', robot_command_sent=False); rng = np.random.default_rng(0); K = 16
def flags(Z, zp):
    Z = Z.astype(np.float64); zp = zp.astype(np.float64); m = Z.mean(0); a = Z - m; b = zp - m
    cos = a @ b / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12); d = np.linalg.norm(Z - zp, axis=1); far = np.zeros(len(Z), bool); far[np.argsort(-d)[:4]] = True
    return dict(OPP=cos < 0, FAR4=far)
def r3(x): return None if x is None else round(float(x), 3)
def outcome(rows, D):
    if not rows: return dict(decisions=0)
    ex = np.array([x['F'][D][x['ch']] for x in rows]); ins = np.array([x['ins'] for x in rows]); F = np.stack([x['F'][D] for x in rows])
    return dict(decisions=len(rows), flagged_share=r3(F.mean()), none_flagged=r3((~F.any(1)).mean()), executed_flagged=int(ex.sum()), executed_flagged_rate=r3(ex.mean()), ins_flagged=r3(ins[ex].mean()) if ex.any() else None, ins_other=r3(ins[~ex].mean()) if (~ex).any() else None)
def versus_own(rows, D):
    a = np.concatenate([x['F'][D] for x in rows]); o = np.concatenate([x['F']['own'] for x in rows])
    return dict(kappa=r3(cohen_kappa_score(a, o)) if o.any() and a.any() else None, own_share=r3(o.mean()), own_recall=r3(a[o].mean()) if o.any() else None)
NAMES = ('OPP', 'FAR4', 'own')
# ---------------------------------------------------------------- SIM
S = os.path.expanduser('~/mcy/data/sim_usb_4070_20261201'); raw = []
for f in sorted(glob.glob(S + '/*/server_records_Q400B_s*_c*.npz')):
    e = np.load(f); tag = os.path.basename(f)[len('server_records_'):-4]; t = np.load(os.path.join(os.path.dirname(f), tag, 'rollout_traj.npz')); suc = t['success'].astype(bool); T = len(t['ee_pos'])
    step = e['step'].astype(int); vs = e['verifier_step'].astype(int); off = len(step) - len(vs); ch = e['chosen'].astype(int); dist = e['dist'].astype(np.float64); cs = e['evid_cs']; N = suc.shape[1]; cl = e['cand_latents'].astype(np.float32)
    for n in range(N):
        first = int(np.flatnonzero(suc[:, n])[0]) if suc[:, n].any() else 10 ** 6
        for k in range(len(vs)):
            r = k + off; s = min(int(step[r]), T - 1)
            if r < 1 or s >= first or not np.isfinite(dist[r, :, n]).all(): continue
            F = flags(cl[r, :, n], cl[r - 1, ch[r - 1, n], n]); F['own'] = dist[r, :, n] > 1.0
            raw.append(dict(F=F, open=bool(cs[k, n] >= 2), stall=bool(cs[k, n] >= 1), ch=int(ch[r, n]), ins=bool(first - s <= 150)))
mov = [x for x in raw if not x['stall'] and not x['open']]; opn = [x for x in raw if x['open']]
sim = dict(decisions=len(raw), moving={D: outcome(mov, D) for D in NAMES}, open={D: outcome(opn, D) for D in NAMES}, versus_own_open={D: versus_own(opn, D) for D in ('OPP', 'FAR4')}, versus_own_moving={D: versus_own(mov, D) for D in ('OPP', 'FAR4')})
def s_judge(D):
    o = sim['open'][D]; m = sim['moving'][D]
    return dict(S3=bool(o['executed_flagged'] >= 15 and o['ins_flagged'] is not None and o['ins_other'] is not None and o['ins_flagged'] >= 2 * o['ins_other']), S4=bool(m['executed_flagged_rate'] <= 0.10))
sim['pass'] = {D: s_judge(D) for D in NAMES}; OUT['sim'] = sim; print('SIM', json.dumps(sim), flush=True)
# ---------------------------------------------------------------- REAL
CACHE = os.path.expanduser('~/mcy/data/real_ms/lat_cache_20261202')
def episode(j, side_aware):
    z = np.load(j['episode_file'], allow_pickle=True)
    if 'plan_full' not in z.files: return []
    p = z['state'].astype(np.float64)[:, :3] * 1000; T = len(p); ps = z['plan_step'].astype(int); n = len(ps); pf = z['plan_full'].astype(np.float32).reshape(n, 16, -1)[:, :, :144]
    sw = z['plan_sw'].astype(bool).reshape(n, 16); ch = z['plan_chosen'].astype(int).reshape(n); op = z['plan_open'].astype(bool).reshape(n); held = z['plan_held'].astype(bool).reshape(n); dist = z['plan_dist'].astype(np.float64).reshape(n, 16)
    sr = z['plan_stall_run'].astype(int).reshape(n); ar = z['plan_any_run'].astype(int).reshape(n); sa = np.asarray(z['success_after'], bool); first = int(np.flatnonzero(sa)[0]) if sa.any() else 10 ** 6
    wrong = (p[:, 1] < -22) if (side_aware and j.get('correct') == '+y') else (p[:, 1] > -22); low = p[:, 2] < 216; out = []; prev = None
    for r in range(n):
        s = min(int(ps[r]), T - 1)
        if not (s >= first or s < 36 or held[r] or ch[r] < 0 or not np.isfinite(dist[r]).all()):
            out.append(dict(PF=pf[r], prev=prev, own=sw[r], open=bool(op[r]), stall=bool(sr[r] >= 1 or ar[r] >= 1), ch=int(ch[r]), ins=bool(first - s <= 300), run=j['episode_file'], wrong_low=bool(low[s] and wrong[s]), first_descent=bool(not low[:s].any() and not low[s])))
        if ch[r] >= 0: prev = pf[r, ch[r]]
    return out
c = np.load(CACHE + '/collect.npz', allow_pickle=True); Zc = c['Z'].astype(np.float32); PFc = c['PFg'].astype(np.float32); Lc = c['lift']; runc = c['run']; ROWS = []
for s_ in sorted(glob.glob(os.path.expanduser('~/mcy/data/real_ms/qdata_20261127/d1201_collect_armed') + '/summary_*.json')):
    j = json.load(open(s_))
    if j.get('episode_file') and not j.get('stopped'): ROWS += episode(j, True)
assert len(ROWS) == len(Zc) and all(a['run'] == b for a, b in zip(ROWS, runc)), (len(ROWS), len(Zc))
mk = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
idx = np.array([i for i, x in enumerate(ROWS) if x['prev'] is not None]); G = np.array([ROWS[i]['run'] for i in idx]); ka = {'OPP': [], 'FAR4': []}; r2 = []
for tr, te in GroupKFold(5).split(idx, groups=G):
    M = mk().fit(PFc[idx[tr]].reshape(-1, 144), Zc[idx[tr]].reshape(-1, 128)); a = {'OPP': [], 'FAR4': []}; b = {'OPP': [], 'FAR4': []}; num = 0.0; den = 0.0
    for i in idx[te]:
        zp = M.predict(ROWS[i]['prev'][None])[0]; zh = M.predict(PFc[i]); ft = flags(Zc[i], zp); fh = flags(zh, zp); num += ((zh - Zc[i]) ** 2).sum(); den += ((Zc[i] - Zc[idx[tr]].reshape(-1, 128).mean(0)) ** 2).sum() if False else 0.0
        for D in a: a[D].append(ft[D]); b[D].append(fh[D])
    zt = Zc[idx[te]].reshape(-1, 128); zh_all = M.predict(PFc[idx[te]].reshape(-1, 144)); r2.append(1 - ((zh_all - zt) ** 2).sum() / ((zt - zt.mean(0)) ** 2).sum())
    for D in a: ka[D].append(cohen_kappa_score(np.concatenate(a[D]), np.concatenate(b[D])))
M = mk().fit(PFc.reshape(-1, 144), Zc.reshape(-1, 128)); real = dict(decisions=len(ROWS), runs=len(set(runc.tolist())), bridge=dict(r2=r3(np.mean(r2)), kappa_true_vs_mapped={D: r3(np.mean(v)) for D, v in ka.items()}))
for i, x in enumerate(ROWS):
    x['lift'] = Lc[i]
    if x['prev'] is None: x['F'] = None; continue
    zp = M.predict(x['prev'][None])[0]; x['Fg'] = flags(Zc[i], zp); x['F'] = flags(M.predict(x['PF']), zp); x['F']['own'] = x['own']
U = [x for x in ROWS if x['F'] is not None]; mov = [x for x in U if not x['stall'] and not x['open']]; opn = [x for x in U if x['open']]
def lift_tab(rows, D):
    if not rows: return dict(decisions=0)
    f = np.concatenate([x['Fg'][D] for x in rows]); l = np.concatenate([x['lift'] for x in rows])
    return dict(decisions=len(rows), flagged_share=r3(f.mean()), lift_share=r3(l.mean()), lift_recall=r3(f[l].mean()) if l.any() else None, lift_rate_flagged=r3(l[f].mean()) if f.any() else None, lift_rate_unflagged=r3(l[~f].mean()) if (~f).any() else None)
real['moving'] = {D: outcome(mov, D) for D in NAMES}; real['open'] = {D: outcome(opn, D) for D in NAMES}; real['versus_own_open'] = {D: versus_own(opn, D) for D in ('OPP', 'FAR4')}
wl = [x for x in opn if x['wrong_low']]
real['regen_open_wrong_low'] = {D: lift_tab(wl, D) for D in ('OPP', 'FAR4')}; real['regen_moving'] = {D: lift_tab(mov, D) for D in ('OPP', 'FAR4')}; real['regen_first_descent'] = {D: lift_tab([x for x in U if x['first_descent']], D) for D in ('OPP', 'FAR4')}
HO = {}
for arm, folder in (('on', 'rr_q525_my_armed'), ('off', 'rr_res_off_armed')):
    h = np.load(CACHE + f'/heldout_{arm}.npz', allow_pickle=True); rows = []
    for f in sorted(glob.glob(os.path.expanduser('~/mcy/data/real_ms/qstop_20261130') + f'/{folder}/summary_*.json')):
        d = json.load(open(f))
        if d['pair'] > 15 or d['correct'] != '-y' or not d.get('episode_file'): continue
        if d['stopped'] and 'left the allowed box' not in d['stopped']: continue
        rows += [x for x in episode(d, False) if x['wrong_low']]
    if len(rows) != len(h['Z']) or any(a['run'] != b for a, b in zip(rows, h['run'])): HO[arm] = dict(aligned=False, rows=len(rows), cache=int(len(h['Z']))); continue
    sel = []
    for i, x in enumerate(rows):
        if x['prev'] is None or not x['open']: continue
        x['Fg'] = flags(h['Z'][i].astype(np.float32), M.predict(x['prev'][None])[0]); x['lift'] = h['lift'][i]; sel.append(x)
    HO[arm] = dict(aligned=True, runs=len({x['run'] for x in sel}), **{D: lift_tab(sel, D) for D in ('OPP', 'FAR4')})
real['heldout_wrong_gate_open'] = HO
def r_judge(D):
    jb = bool(real['bridge']['kappa_true_vs_mapped'][D] >= 0.70) if D != 'own' else True; o = real['open'][D]; out = dict(J=jb)
    if D != 'own':
        t = real['regen_open_wrong_low'][D]; out['R2'] = bool(t.get('lift_recall') is not None and t['lift_recall'] >= 0.70 and t['lift_rate_unflagged'] is not None and t['lift_rate_flagged'] >= 2 * t['lift_rate_unflagged'])
    out['R3'] = (bool(o['executed_flagged'] >= 15 and o['ins_flagged'] is not None and o['ins_other'] is not None and o['ins_flagged'] >= 2 * o['ins_other']) if jb else None); return out
real['pass'] = {D: r_judge(D) for D in NAMES}; OUT['real'] = real; print('REAL', json.dumps(real), flush=True)
V = {}
for D in ('OPP', 'FAR4'):
    a = real['pass'][D]; b = sim['pass'][D]; V[D] = 'LATENT_RELATIVE_OK' if (a['R2'] and a['R3'] and b['S3'] and b['S4']) else 'NOT_SHOWN'
OUT['verdict_primary_OPP'] = V['OPP']; OUT['secondary_FAR4'] = V['FAR4']; print('VERDICT', json.dumps(V)); json.dump(OUT, open(HERE + '/result.json', 'w'), indent=1); open(HERE + '/DONE', 'w').write('done\n')
