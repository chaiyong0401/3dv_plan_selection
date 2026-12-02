"""mode_seq_20261202 REAL part (prereg.json). CPU only: cached candidates + run files."""
import glob, json, os, pickle, sys
import numpy as np, torch
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, os.path.expanduser('~/mcy/reactive_diffusion_policy'))
OUT = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.expanduser('~/mcy/data/real_ms/lat_cache_20261202')
nz = pickle.load(open(os.path.expanduser('~/mcy/reactive_diffusion_policy/data/outputs/real_ms/ldp_tacswap2_20261125/normalizer.pkl'), 'rb'))
def un(pf): return nz['action'].unnormalize(torch.as_tensor(np.asarray(pf, np.float32).reshape(-1, 24, 6))).detach().numpy()
c = np.load(CACHE + '/collect.npz', allow_pickle=True); Zc = c['Z']; PFc = c['PFg']; runc = c['run']; META = {}; FR = []; skipped = []
for s_ in sorted(glob.glob(os.path.expanduser('~/mcy/data/real_ms/qdata_20261127/d1201_collect_armed') + '/summary_*.json')):
    j = json.load(open(s_))
    if not j.get('episode_file') or j.get('stopped'): continue
    z = np.load(j['episode_file'], allow_pickle=True)
    if 'plan_full' not in z.files: continue
    if j.get('correct') not in ('+y', '-y'): skipped.append(os.path.basename(s_)); continue
    side = 1.0 if j['correct'] == '+y' else -1.0; p = z['state'].astype(np.float64)[:, :3] * 1000; T = len(p); ps = z['plan_step'].astype(int); n = len(ps); pf = z['plan_full'].astype(np.float32).reshape(n, 16, -1)[:, :, :144]
    ch = z['plan_chosen'].astype(int).reshape(n); held = z['plan_held'].astype(bool).reshape(n); dist = z['plan_dist'].astype(np.float64).reshape(n, 16); sa = np.asarray(z['success_after'], bool); first = int(np.flatnonzero(sa)[0]) if sa.any() else 10 ** 6
    wrong = (p[:, 1] < -22) if side > 0 else (p[:, 1] > -22); low = p[:, 2] < 216; rows = []
    for r in range(n):
        s = min(int(ps[r]), T - 1)
        if s >= first or s < 36 or held[r] or ch[r] < 0 or not np.isfinite(dist[r]).all(): continue
        lows = np.flatnonzero(low[:s]); ph = 'O'
        if low[s]: ph = 'W' if wrong[s] else 'C'
        elif len(lows) == 0: ph = 'A'
        elif wrong[lows[-1]]: ph = 'L'
        rows.append((ph, side, bool(wrong[s]))); FR.append((pf[r, ch[r]], p[min(s + 12, T - 1), 1] - p[s, 1]))
    META[j['episode_file']] = rows
runs = list(dict.fromkeys(runc.tolist())); PH = []; SD = []; WR = []; RI = []; bad = 0
for ri, rn in enumerate(runs):
    m = META.get(rn); k = int((runc == rn).sum())
    if m is None or len(m) != k: bad += 1; PH += ['X'] * k; SD += [0.0] * k; WR += [False] * k; RI += [ri] * k; continue
    PH += [a for a, _, _ in m]; SD += [b for _, b, _ in m]; WR += [w for _, _, w in m]; RI += [ri] * k
PH = np.array(PH); SD = np.array(SD); WR = np.array(WR); RI = np.array(RI); assert len(PH) == len(Zc)
cy = un(np.stack([a for a, _ in FR]))[:, :12, 1].sum(1); dy = np.array([b for _, b in FR]); rfc = float(np.corrcoef(cy, dy)[0, 1]); fs = float(np.sign(rfc))
U = un(PFc.reshape(-1, 144)).reshape(len(Zc), 16, 24, 6); z12 = U[:, :, :12, 2].mean(2); lift = z12 > 0.06; toward = fs * SD[:, None] * U[:, :, :, 1].sum(2)
fit = RI % 2 == 0; ev = ~fit
def auc(a, b): return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))
res = dict(study='mode_seq_20261202 REAL', robot_command_sent=False, runs=len(runs), runs_not_aligned=bad, runs_without_correct=len(skipped), frame_check_corr=round(rfc, 3), decisions_by_phase={k: int((PH == k).sum()) for k in 'AWLCOX'})
def run(k):
    km = KMeans(k, n_init=10, random_state=0).fit(Zc[fit & (PH == 'W')].reshape(-1, 128).astype(np.float32)); lf = lift[fit & (PH == 'W')].reshape(-1); R = int(np.argmax([lf[km.labels_ == q].mean() for q in range(k)]))
    isR = (km.predict(Zc.reshape(-1, 128).astype(np.float32)) == R).reshape(len(Zc), 16); o = {}
    w = ev & (PH == 'W'); o['U1_kappa_W'] = round(float(cohen_kappa_score(isR[w].ravel(), lift[w].ravel())), 3); o['W'] = dict(decisions=int(w.sum()), R_share=round(float(isR[w].mean()), 3), lift_share=round(float(lift[w].mean()), 3), lift_rate_in_R=round(float(lift[w][isR[w]].mean()), 3))
    a = ev & (PH == 'A'); o['U2_D_share_A'] = round(float(1 - isR[a].mean()), 3); o['A'] = dict(decisions=int(a.sum()), lift_share=round(float(lift[a].mean()), 3))
    l = ev & (PH == 'L'); r_ = isR[l].ravel(); t_ = toward[l].ravel(); v_ = z12[l].ravel()
    o['L'] = dict(decisions=int(l.sum()), R_share=round(float(r_.mean()), 3), toward_median_R=round(float(np.median(t_[r_])), 3), toward_median_D=round(float(np.median(t_[~r_])), 3), vertical_median_R=round(float(np.median(v_[r_])), 3), vertical_median_D=round(float(np.median(v_[~r_])), 3))
    o['U3_auc_toward_L'] = round(auc(t_[r_], t_[~r_]), 3); o['U3_vertical_ok'] = bool(np.median(v_[~r_]) < np.median(v_[r_]))
    for nm, mm in (('L_over_wrong_socket', l & WR), ('L_past_midpoint', l & ~WR)):
        if mm.sum(): o[nm] = dict(decisions=int(mm.sum()), R_share=round(float(isR[mm].mean()), 3), toward_median_R=round(float(np.median(toward[mm][isR[mm]])), 3) if isR[mm].any() else None, toward_median_D=round(float(np.median(toward[mm][~isR[mm]])), 3), down_share_in_D=round(float((z12[mm][~isR[mm]] < 0).mean()), 3), down_share_in_R=round(float((z12[mm][isR[mm]] < 0).mean()), 3) if isR[mm].any() else None)
    o['by_side'] = {('+y' if sd > 0 else '-y'): dict(U1=round(float(cohen_kappa_score(isR[w & (SD == sd)].ravel(), lift[w & (SD == sd)].ravel())), 3) if (w & (SD == sd)).sum() else None, U2=round(float(1 - isR[a & (SD == sd)].mean()), 3) if (a & (SD == sd)).sum() else None) for sd in (1.0, -1.0)}
    o['pass'] = dict(U1=bool(o['U1_kappa_W'] >= 0.60), U2=bool(o['U2_D_share_A'] >= 0.80), U3=bool(o['U3_auc_toward_L'] >= 0.70 and o['U3_vertical_ok'])); return o
res['k3'] = run(3); res['k2_reported'] = run(2); P = res['k3']['pass']; res['verdict'] = 'SUPPORTED' if all(P.values()) else ('PARTIAL' if P['U1'] and (P['U2'] != P['U3']) else 'NOT_SHOWN')
json.dump(res, open(OUT + '/result_real.json', 'w'), indent=1); print(json.dumps(res))
