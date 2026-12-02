"""d4_sim_20261202: build policy_server_selrule_d4_20261202.py = stallr server + the D4 switch mask (env RDP_D4 = threshold). New file only."""
import os, sys
R = os.path.expanduser('~/mcy/reactive_diffusion_policy'); src = open(R + '/policy_server_selrule_stallr_20261117.py').read(); dst = R + '/policy_server_selrule_d4_20261202.py'
assert not os.path.exists(dst), 'exists'
a = "COH = {'lam': 0.0, 'm': 4, 'd': 0, 'R': 12, 'prev': None}\n"; assert src.count(a) == 1
src = src.replace(a, a + "D4P = {'said': False}   # d4_sim_20261202: env RDP_D4 = threshold; switch candidate = mean of the candidate's first 12 commands points against the mean of the previous chosen plan's first 12 commands (6 axes, raw units)\n")
b = "                    sw_ = dist.T > EVID['theta']                                           # (N, k) switch candidates\n"; assert src.count(b) == 1
add = ("                    if os.environ.get('RDP_D4'):\n"
       "                        if COH['prev'] is not None and 'plan_raw' in info and COH['prev'].shape[0] == info['plan_raw'].shape[1]:\n"
       "                            c6_ = COH['prev'][:, :12].float().mean(1); c6_ = c6_ / c6_.norm(dim=-1, keepdim=True).clamp_min(1e-6)   # (N, 6)\n"
       "                            sw_ = (-(info['plan_raw'][:, :, :12].float().mean(2) * c6_[None]).sum(-1) > float(os.environ['RDP_D4'])).T   # (N, k)\n"
       "                        else: sw_ = torch.zeros_like(sw_)\n"
       "                        if not D4P['said']: print('[d4] switch mask = opposite of the previous chosen plan, threshold', os.environ['RDP_D4'], flush=True); D4P['said'] = True\n")
open(dst, 'w').write(src.replace(b, b + add)); print('written', dst)
