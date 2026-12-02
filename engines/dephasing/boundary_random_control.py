"""Selected numerical helpers from the recorded production source."""
import torch

import local_disentangler as local

original = local.optimize_pair

rng = torch.Generator().manual_seed(8241)

def with_restarts(theta, options, progress=None):
    best, info = original(theta, options, progress)
    trials = [dict(start='identity', **info)]
    # Only challenge a stationary identity start; never accept worse entropy.
    if info['entropy_before'] - info['entropy_after'] < 1e-9:
        n = theta.shape[2]*theta.shape[5]
        for scale in (.05,.5):
            z = torch.randn((n,n),generator=rng,dtype=torch.float64) + 1j*torch.randn((n,n),generator=rng,dtype=torch.float64)
            h = (z+z.mH)/2
            unitary = torch.linalg.matrix_exp(1j*scale*h/n**.5)
            candidate, trial = original(local.transform(theta,unitary),options,progress)
            trial['start'] = f'random_scale_{scale}'
            trial['initial_rotation_defect'] = float(torch.linalg.matrix_norm(unitary.mH@unitary-torch.eye(n)))
            trials.append(trial)
            if trial['entropy_after'] < info['entropy_after']-1e-12:
                best=candidate;info=dict(trial,entropy_before=trials[0]['entropy_before'])
    info['initialization_trials']=trials
    return best,info
