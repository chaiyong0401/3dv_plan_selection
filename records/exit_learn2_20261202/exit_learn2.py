"""exit_learn2_20261202 (prereg.json). CPU only. Same recipe as exit_learn; threshold = fit-set stall-exit rate; tested on data not used before."""
import glob, json, os, pickle, sys
import numpy as np, torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import cohen_kappa_score, roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = dict(study='exit_learn2_20261202', robot_command_sent=False)
def r3(x): return None if x is None else round(float(x), 3)
def learn(fit, test):
    tr = [x for x in fit if x['stall'] and x['exit'] is not None]; X = np.stack([x['Z'][x['ch']] - x['zp'] for x in tr]); y = np.array([x['exit'] for x in tr]); base = float(y.mean())
    M = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X, y)
    for x in test:
        p = M.predict_proba(x['Z'] - x['zp'])[:, 1]; x['p'] = p; x['F'] = dict(PB=p >= base, P50=p >= 0.5, own=x['own'])
    te = [x for x in test if x['stall'] and x['exit'] is not None]; yt = np.array([x['exit'] for x in te]); pt = np.array([x['p'][x['ch']] for x in te])
    return dict(fit_samples=len(tr), threshold_base_rate=r3(base), test_samples=len(te), test_exit_rate=r3(yt.mean()), L_auc=r3(roc_auc_score(yt, pt)) if 0 < yt.mean() < 1 else None)
def outcome(rows, D):
    if not rows: return dict(decisions=0)
    ex = np.array([x['F'][D][x['ch']] for x in rows]); ins = np.array([x['ins'] for x in rows]); F = np.stack([x['F'][D] for x in rows])
    return dict(decisions=len(rows), flagged_share=r3(F.mean()), none_flagged=r3((~F.any(1)).mean()), executed_flagged=int(ex.sum()), executed_flagged_rate=r3(ex.mean()), ins_flagged=r3(ins[ex].mean()) if ex.any() else None, ins_other=r3(ins[~ex].mean()) if (~ex).any() else None)
def versus_own(rows, D):
    if not rows: return None
    a = np.concatenate([x['F'][D] for x in rows]); o = np.concatenate([x['F']['own'] for x in rows])
    return dict(kappa=r3(cohen_kappa_score(a, o)) if o.any() and a.any() and not a.all() else None, own_recall=r3(a[o].mean()) if o.any() else None)
def p2(o): return bool(o.get('executed_flagged', 0) >= 15 and o['ins_flagged'] is not None and o['ins_other'] is not None and o['ins_flagged'] >= 2 * o['ins_other'])
NAMES = ('PB', 'P50', 'own')
def tables(rows):
    mov = [x for x in rows if not x['stall'] and not x['open']]; opn = [x for x in rows if x['open']]
    return dict(decisions=len(rows), moving={D: outcome(mov, D) for D in NAMES}, open={D: outcome(opn, D) for D in NAMES}, versus_own_open={D: versus_own(opn, D) for D in ('PB', 'P50')})
# ---------------------------------------------------------------- SIM
seed_of = lambda f: os.path.basename(f).split('_s')[-1].split('_c')[0]
def sim_rows(files, rollout_dir):
    raw = []
    for f in files:
        e = np.load(f); tag = os.path.basename(f)[len('server_records_'):-4]; t = np.load(os.path.join(rollout_dir(f), tag, 'rollout_traj.npz')); suc = t['success'].astype(bool); T = len(t['ee_pos'])
        step = e['step'].astype(int); vs = e['verifier_step'].astype(int); off = len(step) - len(vs); ch = e['chosen'].astype(int); dist = e['dist'].astype(np.float64); cs = e['evid_cs']; N = suc.shape[1]; cl = e['cand_latents'].astype(np.float32)
        for n in range(N):
            first = int(np.flatnonzero(suc[:, n])[0]) if suc[:, n].any() else 10 ** 6
            for k in range(len(vs)):
                r = k + off; s = min(int(step[r]), T - 1)
                if r < 1 or s >= first or not np.isfinite(dist[r, :, n]).all(): continue
                ex = None if k + 1 >= len(vs) else bool(cs[k + 1, n] < 1 or int(step[r + 1]) >= first)
                raw.append(dict(Z=cl[r, :, n].astype(np.float64), zp=cl[r - 1, ch[r - 1, n], n].astype(np.float64), own=dist[r, :, n] > 1.0, open=bool(cs[k, n] >= 2), stall=bool(cs[k, n] >= 1), ch=int(ch[r, n]), ins=bool(first - s <= 150), exit=ex))
    return raw
F4 = [f for f in sorted(glob.glob(os.path.expanduser('~/mcy/data/sim_usb_4070_20261201') + '/*/server_records_Q400B_s*_c*.npz')) if seed_of(f) == '20260921']; fit = sim_rows(F4, os.path.dirname)
E5 = os.path.expanduser('~/mcy/manifeel/data/outputs/lat_dict_sim_20261202/eval'); sim = {}
for arm in ('Q400B', 'DICT'):
    T5 = [f for f in sorted(glob.glob(E5 + f'/server_records_{arm}_s*_c*.npz')) if seed_of(f) in ('20260922', '20260923')]; test = sim_rows(T5, lambda f: E5); L = learn(fit, test); sim[arm] = dict(files=len(T5), learn=L, **tables(test))
sim['pass'] = {D: dict(S3=p2(sim['Q400B']['open'][D]), S4=bool(sim['Q400B']['moving'][D]['executed_flagged_rate'] <= 0.10)) for D in NAMES}; OUT['sim'] = sim; print('SIM', json.dumps(sim), flush=True)
# ---------------------------------------------------------------- REAL
sys.path.insert(0, os.path.expanduser('~/mcy/reactive_diffusion_policy')); CACHE = os.path.expanduser('~/mcy/data/real_ms/lat_cache_20261202')
nz = pickle.load(open(os.path.expanduser('~/mcy/reactive_diffusion_policy/data/outputs/real_ms/ldp_tacswap2_20261125/normalizer.pkl'), 'rb'))
def un(pf): return nz['action'].unnormalize(torch.as_tensor(np.asarray(pf, np.float32).reshape(-1, 24, 6))).detach().numpy()
c = np.load(CACHE + '/collect.npz', allow_pickle=True); MAP = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(c['PFg'].astype(np.float32).reshape(-1, 144), c['Z'].astype(np.float32).reshape(-1, 128))
def episode(j):
    z = np.load(j['episode_file'], allow_pickle=True); out = []
    if 'plan_full' not in z.files: return out
    p = z['state'].astype(np.float64)[:, :3] * 1000; T = len(p); ps = z['plan_step'].astype(int); n = len(ps); pf = z['plan_full'].astype(np.float32).reshape(n, 16, -1)[:, :, :144]
    sw = z['plan_sw'].astype(bool).reshape(n, 16); ch = z['plan_chosen'].astype(int).reshape(n); op = z['plan_open'].astype(bool).reshape(n); held = z['plan_held'].astype(bool).reshape(n); dist = z['plan_dist'].astype(np.float64).reshape(n, 16)
    st = (z['plan_stall_run'].astype(int).reshape(n) >= 1) | (z['plan_any_run'].astype(int).reshape(n) >= 1); sa = np.asarray(z['success_after'], bool); first = int(np.flatnonzero(sa)[0]) if sa.any() else 10 ** 6
    wrong = (p[:, 1] < -22) if j.get('correct') == '+y' else (p[:, 1] > -22); low = p[:, 2] < 216; prev = None
    for r in range(n):
        s = min(int(ps[r]), T - 1)
        if not (s >= first or s < 36 or held[r] or ch[r] < 0 or not np.isfinite(dist[r]).all()) and prev is not None:
            ex = None if r + 1 >= n else bool((not st[r + 1]) or int(ps[r + 1]) >= first)
            out.append(dict(Z=MAP.predict(pf[r]).astype(np.float64), zp=MAP.predict(prev[None])[0].astype(np.float64), lift=un(pf[r])[:, :12, 2].mean(1) > 0.06, own=sw[r], open=bool(op[r]), stall=bool(st[r]), ch=int(ch[r]), ins=bool(first - s <= 300), exit=ex, wrong_low=bool(low[s] and wrong[s]), arm=j.get('arm'), run=j['episode_file']))
        if ch[r] >= 0: prev = pf[r, ch[r]]
    return out
FIT = []
for s_ in sorted(glob.glob(os.path.expanduser('~/mcy/data/real_ms/qdata_20261127/d1201_collect_armed') + '/summary_*.json')):
    j = json.load(open(s_))
    if j.get('episode_file') and not j.get('stopped'): FIT += episode(j)
TEST = []; nruns = 0
for folder in ('rr_q1_my_armed', 'rr_q525_my_armed'):
    for s_ in sorted(glob.glob(os.path.expanduser('~/mcy/data/real_ms/qstop_20261130') + f'/{folder}/summary_*.json')):
        j = json.load(open(s_))
        if not j.get('episode_file') or j.get('correct') not in ('+y', '-y'): continue
        if j.get('stopped') and 'left the allowed box' not in j['stopped']: continue
        rows = episode(j); TEST += rows; nruns += bool(rows)
real = dict(fit_decisions=len(FIT), test_runs=nruns, learn=learn(FIT, TEST), **tables(TEST))
def lift_tab(rows, D):
    if not rows: return dict(decisions=0)
    f = np.concatenate([x['F'][D] for x in rows]); l = np.concatenate([x['lift'] for x in rows])
    return dict(decisions=len(rows), runs=len({x['run'] for x in rows}), flagged_share=r3(f.mean()), lift_share=r3(l.mean()), lift_recall=r3(f[l].mean()) if l.any() else None, lift_rate_flagged=r3(l[f].mean()) if f.any() else None, lift_rate_unflagged=r3(l[~f].mean()) if (~f).any() else None)
wl = [x for x in TEST if x['open'] and x['wrong_low']]; real['open_wrong_low'] = {D: lift_tab(wl, D) for D in NAMES}
real['by_arm'] = {a: dict(open={D: outcome([x for x in TEST if x['open'] and x['arm'] == a], D) for D in NAMES}, open_wrong_low={D: lift_tab([x for x in wl if x['arm'] == a], D) for D in NAMES}) for a in sorted({x['arm'] for x in TEST})}
def rj(D):
    t = real['open_wrong_low'][D]; return dict(R2=bool(t.get('lift_recall') is not None and t['lift_recall'] >= 0.70 and t['lift_rate_flagged'] is not None and t['lift_rate_unflagged'] is not None and t['lift_rate_flagged'] >= 2 * t['lift_rate_unflagged']), R3=p2(real['open'][D]))
real['pass'] = {D: rj(D) for D in NAMES}; OUT['real'] = real; print('REAL', json.dumps(real), flush=True)
V = {D: ('LEARNED_OK' if (real['pass'][D]['R2'] and real['pass'][D]['R3'] and sim['pass'][D]['S3'] and sim['pass'][D]['S4']) else 'NOT_SHOWN') for D in ('PB', 'P50')}
OUT['verdict_primary_PB'] = V['PB']; OUT['reported_P50'] = V['P50']; print('VERDICT', json.dumps(V)); json.dump(OUT, open(HERE + '/result.json', 'w'), indent=1); open(HERE + '/DONE', 'w').write('done\n')
