"""ctx_mode_20261202 REAL part (prereg.json). GPU inference on recorded observations only; no robot."""
import glob, json, os, sys
import numpy as np, torch
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
OUT = os.path.dirname(os.path.abspath(__file__)); RR = os.path.expanduser('~/mcy/3dv_plan_selection/realrobot'); sys.path[:0] = [RR, os.path.join(RR, '..', 'rdp_side')]
import policy_core as PC
from policy_core import PolicyCore
from sensors_zmq import decode_resize
O = os.path.expanduser('~/mcy/reactive_diffusion_policy/data/outputs/real_ms'); K = 16; CACHE = os.path.expanduser('~/mcy/data/real_ms/lat_cache_20261202')
CAP = {}; _orig = PC.S.select_latent
def _wrap(*a, **k):
    out = _orig(*a, **k); CAP['z'] = out[2]['cands'].detach().float().cpu().numpy(); return out
PC.S.select_latent = _wrap
core = PolicyCore(O + '/ldp_tacswap2_20261125/checkpoints/epoch60_backup.ckpt', O + '/at_20261120/checkpoints/latest.ckpt', None, q='none', evid=None, record=True, task='real_ms_c8d_ldp_wrist', select_k=K, state_view='z_tilt')
_un = core.policy.normalizer['action'].unnormalize; H = core.obs_steps * core.ratio + 2
def un(pf): return _un(torch.as_tensor(np.asarray(pf, np.float32)).reshape(-1, 1, 24, 6).to(core.device)).detach().cpu().numpy()[:, 0]   # (n, 24, 6)
def regen(e, t):
    ends = e['wrist_jpeg_ends']; s0 = np.r_[0, ends[:-1]]; a0 = max(0, t - H); core.reset(1)
    for i, k in enumerate(range(a0, t + 1)):
        core.push_frame({'wrist': np.moveaxis(decode_resize(e['wrist_jpeg'][s0[k]:ends[k]], (240, 426)).astype(np.float32) / 255, -1, 0)[None], 'state': e['state'][k][None].copy(), 'contact_8d_right': e['contact_8d_right'][k].astype(np.float32)[None]}, fill=(i == 0))
    _, info = core.plan(core.snapshot(), seed=7); return CAP['z'].reshape(K, -1).astype(np.float32), info['plan_full'].astype(np.float32).reshape(K, -1)[:, :144]
ROWS = []; FR = []; files = sorted(glob.glob(os.path.expanduser('~/mcy/data/real_ms/qstop_20261130/rr_q1_my_armed/summary_*.json')))[22:62]; used = 0
for f in files:
    d = json.load(open(f))
    if not d.get('episode_file') or (d.get('stopped') and 'left the allowed box' not in str(d['stopped'])): continue
    z = np.load(d['episode_file'], allow_pickle=True)
    if 'plan_full' not in z.files: continue
    used += 1; e = {k: z[k] for k in z.files if k.startswith('plan_') or k in ('wrist_jpeg', 'wrist_jpeg_ends', 'state', 'contact_8d_right', 'success_after')}
    side = 1.0 if d['correct'] == '+y' else -1.0; p = e['state'].astype(np.float64)[:, :3] * 1000; T = len(p); ps = e['plan_step'].astype(int); n = len(ps); pf = e['plan_full'].astype(np.float32).reshape(n, 16, -1)[:, :, :144]
    ch = e['plan_chosen'].astype(int).reshape(n); op = e['plan_open'].astype(bool).reshape(n); held = e['plan_held'].astype(bool).reshape(n); dist = e['plan_dist'].astype(np.float64).reshape(n, 16); own = e['plan_sw'].astype(bool).reshape(n, 16)
    sa = np.asarray(e['success_after'], bool); ok_run = bool(sa.any()); first = int(np.flatnonzero(sa)[0]) if ok_run else 10 ** 6; wrong = (p[:, 1] < -22) if side > 0 else (p[:, 1] > -22); low = p[:, 2] < 216
    for r in range(n):
        s = min(int(ps[r]), T - 1)
        if s >= first or s < 36 or held[r] or ch[r] < 0 or not np.isfinite(dist[r]).all(): continue
        FR.append((pf[r, ch[r]], p[min(s + 12, T - 1), 1] - p[s, 1]))
        if not (low[s] and wrong[s] and op[r]): continue
        up = [t for t in range(s + 1, min(T, first, s + 90)) if not low[t]]; outc = 'stayed'
        if up:
            dn = [t for t in range(up[0] + 1, min(T, first + 1)) if low[t]]; outc = 'none' if not dn else ('returned' if wrong[dn[0]] else 'crossed')
        Z, PFg = regen(e, s); ROWS.append(dict(Z=Z, PFg=PFg, PF=pf[r], ch=int(ch[r]), own=own[r], side=side, run=os.path.basename(d['episode_file']), ok=ok_run, arm=str(d.get('arm')), outc=outc))
print('runs used', used, 'context decisions', len(ROWS), 'runs with context', len({x['run'] for x in ROWS}), flush=True)
res = dict(study='ctx_mode_20261202 REAL', robot_command_sent=False, runs_used=used, context_decisions=len(ROWS), runs_with_context=len({x['run'] for x in ROWS}), failed_runs_with_context=len({x['run'] for x in ROWS if not x['ok']}))
# frame check
cy = un(np.stack([a for a, _ in FR]))[:, :12, 1].sum(1); dy = np.array([b for _, b in FR]); rfc = float(np.corrcoef(cy, dy)[0, 1]); fs = float(np.sign(rfc)); res['frame_check'] = dict(n=len(FR), corr_plan_y_vs_measured_dy=round(rfc, 3), judgeable=bool(abs(rfc) >= 0.5))
# dictionary from rr_q525 (cached), applied unchanged
h = np.load(CACHE + '/heldout_on.npz', allow_pickle=True); m = h['open'].astype(bool); Zd = h['Z'][m].reshape(-1, 128).astype(np.float32); Ld = h['lift'][m].reshape(-1); km = KMeans(3, n_init=10, random_state=0).fit(Zd); rc = int(np.argmax([Ld[km.labels_ == c].mean() for c in range(3)]))
Z = np.stack([x['Z'] for x in ROWS]); N = len(ROWS); Zf = Z.reshape(-1, 128); PFg = np.stack([x['PFg'] for x in ROWS]).reshape(-1, 144); U = un(PFg); lift = U[:, :12, 2].mean(1) > 0.06; side = np.repeat([x['side'] for x in ROWS], K); grp = np.repeat([x['run'] for x in ROWS], K)
cid = km.predict(Zf); rec = cid == rc; kap = float(cohen_kappa_score(rec, lift))
res['R1'] = dict(candidates=int(len(Zf)), lift_share=round(float(lift.mean()), 3), recovery_share=round(float(rec.mean()), 3), lift_rate_in_recovery=round(float(lift[rec].mean()), 3), kappa=round(kap, 3), kappa_by_correct_side={('+y' if s > 0 else '-y'): round(float(cohen_kappa_score(rec[side == s], lift[side == s])), 3) for s in np.unique(side)}, **{'pass': bool(kap >= 0.60)})
# sub-modes inside the recovery cluster
def auc(a, b): return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))
toward = fs * side * U[:, :, 1].sum(1); Zr = Zf[rec]; k2 = KMeans(2, n_init=10, random_state=0).fit(Zr); sub = k2.labels_; a = auc(toward[rec][sub == 1], toward[rec][sub == 0]); cross = 1 if a >= 0.5 else 0; a = max(a, 1 - a)
res['R2'] = dict(recovery_candidates=int(rec.sum()), sub_shares=[round(float((sub == q).mean()), 3) for q in (0, 1)], toward_median_cross=round(float(np.median(toward[rec][sub == cross])), 3), toward_median_other=round(float(np.median(toward[rec][sub != cross])), 3), auc=round(a, 3),
                 lift_rate_cross=round(float(lift[rec][sub == cross].mean()), 3), lift_rate_other=round(float(lift[rec][sub != cross].mean()), 3), judgeable=res['frame_check']['judgeable'], **{'pass': bool(res['frame_check']['judgeable'] and a >= 0.75)})
# 3 classes for the recorded plans: 0 = not recovery, 1 = recovery/come-back, 2 = recovery/cross
y3 = np.zeros(len(Zf), int); y3[np.flatnonzero(rec)[sub != cross]] = 1; y3[np.flatnonzero(rec)[sub == cross]] = 2
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)); ng = len(set(grp)); pred = cross_val_predict(clf, PFg, y3, groups=grp, cv=GroupKFold(min(5, ng))); acc3 = float((pred == y3).mean()); acc_rec = float(((pred > 0) == (y3 > 0)).mean()); clf.fit(PFg, y3)
res['map'] = dict(accuracy_3class=round(acc3, 3), accuracy_recovery=round(acc_rec, 3), ok=bool(acc_rec >= 0.8))
T3 = {}; avail = []; byrun = {}
for x in ROWS:
    c16 = clf.predict(x['PF']); c = int(c16[x['ch']]); T3.setdefault(c, []).append(x['outc']); byrun.setdefault((x['ok'], x['run']), []).append(c)
    if c == 1: avail.append(bool((c16 == 2).any()))
def tab(v): return {o: int(sum(1 for q in v if q == o)) for o in ('crossed', 'returned', 'stayed', 'none')}
def rate(v): t = tab(v); m_ = t['crossed'] + t['returned']; return None if m_ == 0 else round(t['crossed'] / m_, 3)
res['R3'] = dict(chosen_not_recovery=tab(T3.get(0, [])), chosen_come_back=tab(T3.get(1, [])), chosen_cross=tab(T3.get(2, [])), crossed_rate_cross=rate(T3.get(2, [])), crossed_rate_come_back=rate(T3.get(1, [])), cross_candidate_present_when_come_back_chosen=None if not avail else round(float(np.mean(avail)), 3), n_come_back_chosen=len(avail))
a_, b_ = res['R3']['crossed_rate_cross'], res['R3']['crossed_rate_come_back']; res['R3']['pass'] = bool(res['map']['ok'] and a_ is not None and b_ is not None and a_ - b_ >= 0.20)
def mix(okflag):
    v = [c for (o, _), cs in byrun.items() if o == okflag for c in cs]; return dict(runs=sum(1 for (o, _) in byrun if o == okflag), decisions=len(v), not_recovery=round(float(np.mean([c == 0 for c in v])), 3) if v else None, come_back=round(float(np.mean([c == 1 for c in v])), 3) if v else None, cross=round(float(np.mean([c == 2 for c in v])), 3) if v else None)
res['chosen_mix_at_context'] = dict(failed_runs=mix(False), successful_runs=mix(True))
res['verdict'] = 'SUPPORTED' if res['R1']['pass'] and res['R2']['pass'] else ('PARTIAL' if res['R1']['pass'] else 'NOT_SHOWN')
np.savez_compressed(CACHE + '/rr_q1_context.npz', Z=Z.astype(np.float16), PFg=PFg.reshape(N, K, 144).astype(np.float16), run=np.array([x['run'] for x in ROWS]), ok=np.array([x['ok'] for x in ROWS]), side=np.array([x['side'] for x in ROWS]), outc=np.array([x['outc'] for x in ROWS]), ch=np.array([x['ch'] for x in ROWS]), PF=np.stack([x['PF'] for x in ROWS]).astype(np.float16))
json.dump(res, open(OUT + '/result_real.json', 'w'), indent=1); print(json.dumps(res))
