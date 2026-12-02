"""Fixed-target physical Hilbert--Schmidt fitting with matrix-free local GN.

Same physical objective as physical_density_sweeps, with two fixed-shape
candidate cores per update (one-site updates are also supported). Candidate
cores use a mixed-canonical gauge and internal Schmidt balancing. Four-layer
environments use exact sparse checkpoints; density MPO cores, local residual
arrays, Gram eigenfactors, and Jacobians are not stored.
Gauss--Newton products differentiate overlaps with tangent density networks.
All accepted steps are checked against the unchanged physical-state cost.
"""
from __future__ import annotations

import math
import time

import torch
from torch.utils.checkpoint import checkpoint

from .physical_density_sweeps import _move_right, _move_left
from .uhlmann_tn import right_canonicalize_lpdo
from .two_site_kraus import compress_two_site_kraus

ALGORITHM_VERSION = "matrix_free_local_physical_gauss_newton_v2"


def _cache_stride(length, stride):
    if stride < 0:
        raise ValueError("Environment cache stride must be nonnegative")
    return min(length, stride or math.ceil(math.sqrt(length)))


class SweepEnvironments:
    """Exact half-chain contractions at checkpoints and in one active block.

    Access cuts in increasing order for a right sweep, decreasing for a left
    sweep. Only cores on the already-swept side may have changed. Reconstruction
    uses exclusively the untouched side of the active optimization block.
    stride=1 retains the full cache; stride=0 uses ceil(sqrt(L)).
    """
    @torch.no_grad()
    def __init__(self, x, y, direction, stride=0):
        if direction not in ("right", "left"):
            raise ValueError("Direction must be right or left")
        self.x, self.y, self.direction = x, y, direction
        self.length = len(x)
        self.stride = _cache_stride(self.length, stride)
        cuts = set(range(0, self.length, self.stride)) | {self.length}
        self.checkpoints, self.block = {}, {}
        self.last_cut = -1 if direction == "right" else self.length+1
        env = _boundary(x[0])
        boundary = self.length if direction == "right" else 0
        self.checkpoints[boundary] = env
        sites = range(self.length-1, -1, -1) if direction == "right" else range(self.length)
        for i in sites:
            env = (right_transfer(env, x[i], y[i]) if direction == "right"
                   else left_transfer(env, x[i], y[i]))
            cut = i if direction == "right" else i+1
            if cut in cuts:
                self.checkpoints[cut] = env

    @torch.no_grad()
    def __getitem__(self, cut):
        if not 0 <= cut <= self.length:
            raise IndexError(cut)
        if ((self.direction == "right" and cut < self.last_cut) or
                (self.direction == "left" and cut > self.last_cut)):
            raise ValueError("Environment cuts must follow the sweep direction")
        self.last_cut = cut
        if cut in self.checkpoints:
            self.block.clear()
            return self.checkpoints[cut]
        if cut not in self.block:
            self.block.clear()
            if self.direction == "right":
                boundary = min(self.length, (cut//self.stride+1)*self.stride)
                env = self.checkpoints[boundary]
                for i in range(boundary-1, cut-1, -1):
                    env = right_transfer(env, self.x[i], self.y[i])
                    self.block[i] = env
            else:
                boundary = cut//self.stride*self.stride
                env = self.checkpoints[boundary]
                for i in range(boundary, cut):
                    env = left_transfer(env, self.x[i], self.y[i])
                    self.block[i+1] = env
        return self.block[cut]


@torch.no_grad()
def _balance_pair(left, right):
    """Exact internal Schmidt gauge, with sqrt(s) shared by the two cores.

    Factor only D-sized matrices after thin QR; never materialize the merged
    two-site core. Retain every singular value. For a numerically deficient
    bond retain the original gauge (up to scalar balancing): splitting a zero
    into two zero factors would remove first-order rank-enrichment directions.
    """
    dl, bond, d, k = left.shape
    _, dr, e, h = right.shape
    ql, rl = torch.linalg.qr(left.permute(0, 2, 3, 1).reshape(-1, bond))
    qr, rr = torch.linalg.qr(right.reshape(bond, -1).mH)
    u, s, vh = torch.linalg.svd(rl @ rr.mH, full_matrices=False)
    if s.numel() < bond or float(s[-1]) <= torch.finfo(s.dtype).eps*float(s[0]):
        return _scalar_balance_pair(left, right)
    root = s.sqrt()
    a = (ql @ u)*root
    b = root[:, None]*(vh @ qr.mH)
    return (a.reshape(dl, d, k, bond).permute(0, 3, 1, 2).contiguous(),
            b.reshape(bond, dr, e, h))


def _scalar_balance_pair(left, right):
    a, b = torch.linalg.vector_norm(left), torch.linalg.vector_norm(right)
    if float(a) == 0 or float(b) == 0:
        return left, right
    ratio = float(b/a)**.5
    return left*ratio, right/ratio


def _quad(env, a, b, c, d):
    first = torch.einsum("abcd,aAp->bcdAp", env, a.conj())
    second = torch.einsum("bcdAp,cCp->bdAC", first, c)
    third = torch.einsum("bdAC,bBq->dACBq", second, b)
    return torch.einsum("dACBq,dDq->ABCD", third, d.conj())


def transfer(env, a, b, c, d, *, force_chunked=False):
    """Transfer for conj(a)*b*c*conj(d), tracing paired physical/aux legs.

    Chunk auxiliary indices to keep intermediates O(D^4 d), independent of
    Kraus dimensions. Checkpoint each chunk during differentiation so its
    large intermediates are recomputed, not retained across all chunks.
    """
    if not force_chunked and max(*env.shape, a.shape[1], b.shape[1], c.shape[1], d.shape[1]) <= 12:
        return torch.einsum("abcd,aApk,bBqk,cCph,dDqh->ABCD", env,
                            a.conj(), b, c, d.conj())
    result = None
    gradients = torch.is_grad_enabled() and any(t.requires_grad for t in (env, a, b, c, d))
    for k in range(a.shape[3]):
        for h in range(c.shape[3]):
            inputs = (env, a[..., k], b[..., k], c[..., h], d[..., h])
            value = (checkpoint(_quad, *inputs, use_reentrant=False)
                     if gradients else _quad(*inputs))
            result = value if result is None else result+value
    return result


def left_transfer(env, x, y):
    return transfer(env, x, x, y, y)


def right_transfer(env, x, y):
    return left_transfer(env, x.transpose(0, 1), y.transpose(0, 1))


def _boundary(reference):
    return torch.ones((1, 1, 1, 1), device=reference.device, dtype=reference.dtype)


@torch.no_grad()
def overlap(x, y):
    env = _boundary(x[0])
    for a, b in zip(x, y):
        env = left_transfer(env, a, b)
    return env.squeeze().real


@torch.no_grad()
def _environments(x, y, direction):
    if direction == "right":
        result = [None]*(len(x)+1)
        result[-1] = _boundary(x[0])
        for i in range(len(x)-1, -1, -1):
            result[i] = right_transfer(result[i+1], x[i], y[i])
    else:
        result = [_boundary(x[0])]
        for a, b in zip(x, y):
            result.append(left_transfer(result[-1], a, b))
    return result


def _block_overlap(left, right, x, ket, bra=None):
    env = left
    bra = ket if bra is None else bra
    for a, b, c in zip(x, ket, bra):
        env = transfer(env, a, a, b, c)
    return (env*right).sum().real


def _dot(a, b):
    return torch.vdot(a.reshape(-1), b.reshape(-1)).real


def _cg(operator, rhs, *, iterations, relative_tolerance):
    solution = torch.zeros_like(rhs)
    residual, direction = rhs.clone(), rhs.clone()
    squared = _dot(residual, residual)
    initial = float(squared)
    count, reason = 0, "iteration_limit"
    if initial == 0:
        return solution, dict(iterations=0, relative_residual=0., stop_reason="zero_rhs")
    for count in range(1, iterations+1):
        image = operator(direction)
        curvature = _dot(direction, image)
        if not bool(torch.isfinite(curvature)) or float(curvature) <= 0:
            reason = "nonpositive_curvature"
            break
        step = squared/curvature
        solution += step*direction
        residual -= step*image
        next_squared = _dot(residual, residual)
        if float(next_squared) <= relative_tolerance**2*initial:
            squared, reason = next_squared, "relative_residual"
            break
        direction = residual+(next_squared/squared)*direction
        squared = next_squared
    return solution, dict(iterations=count, relative_residual=math.sqrt(max(0.,float(squared)/initial)),
                         stop_reason=reason)


class LocalProblem:
    """Local physical cost/gradient and GN products using only TN overlaps."""
    def __init__(self, initial, source, environments, purity):
        self.shapes = [a.shape for a in initial]
        self.sizes = [a.numel() for a in initial]
        self.source = [a.detach() for a in source]
        self.left, self.right, self.cross_left, self.cross_right = environments
        self.purity = purity.detach()

    def pack(self, cores):
        return torch.cat([a.detach().reshape(-1) for a in cores])

    def unpack(self, vector):
        return [a.reshape(shape) for a, shape in zip(torch.split(vector, self.sizes), self.shapes)]

    def scalar(self, vector):
        cores = self.unpack(vector)
        yy = _block_overlap(self.left, self.right, cores, cores)
        xy = _block_overlap(self.cross_left, self.cross_right, self.source, cores)
        return (yy-2*xy)/self.purity+1.

    @torch.enable_grad()
    def value_gradient(self, vector):
        parameter = vector.detach().requires_grad_(True)
        cost = self.scalar(parameter)
        gradient = torch.autograd.grad(cost, parameter)[0]
        return float(cost.detach()), gradient.detach()

    @torch.enable_grad()
    def gauss_newton(self, vector, direction):
        parameter = vector.detach().requires_grad_(True)
        source = self.unpack(parameter)
        fixed = self.unpack(vector.detach())
        tangent = self.unpack(direction.detach())
        # d rho = sum_i (dY_i Y_i^dagger + Y_i dY_i^dagger).
        # The bra term is the conjugate of the ket term for Hermitian rho.
        # Differentiating w.r.t. the other copy gives 2 J^T J / purity,
        # with first-order autograd only; no stored Jacobian or Hessian.
        value = parameter.real.sum()*0.
        for i in range(len(fixed)):
            ket = list(fixed)
            ket[i] = tangent[i]
            value = value+2*_block_overlap(self.left, self.right, source, ket, fixed)/self.purity
        return 2*torch.autograd.grad(value, parameter)[0].detach()


@torch.no_grad()
def _fit_pair(candidate, source, site, environments, purity, *, iterations,
              cg_iterations, cg_tolerance, tolerance, width=2, canonical_balance=True):
    pair = [a.clone() for a in candidate[site:site+width]]
    if width == 2:
        if canonical_balance:
            pair = list(_balance_pair(*pair))
        else:
            # v1 scalar balancing, retained for matched comparisons.
            pair = list(_scalar_balance_pair(*pair))
    problem = LocalProblem(pair, source[site:site+width], environments, purity)
    vector = problem.pack(pair)
    cost, gradient = problem.value_gradient(vector)
    initial, history, steps = cost, [cost], []
    eps = torch.finfo(vector.real.dtype).eps
    damping = 1e-4
    reason = "iteration_limit"
    for iteration in range(iterations):
        if cost <= tolerance:
            reason = "physical_cost_tolerance"
            break
        if not math.isfinite(cost) or not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError("Nonfinite physical-density cost or gradient")
        accepted = False
        for trial in range(4):
            step, cg = _cg(lambda v: problem.gauss_newton(vector, v)+damping*v,
                -gradient, iterations=cg_iterations, relative_tolerance=cg_tolerance)
            slope = float(_dot(gradient, step))
            alpha = 1.
            for backtrack in range(14):
                proposed = vector+alpha*step
                proposed_cost = float(problem.scalar(proposed))
                # Strict improvement above floating-point noise; accepting a
                # near-zero cost also terminates a numerically exact fit.
                if (math.isfinite(proposed_cost) and
                    (proposed_cost <= cost+1e-4*alpha*min(slope, 0.) or proposed_cost <= tolerance)):
                    accepted = True
                    break
                alpha *= .5
            steps.append(dict(damping=damping, step_size=alpha, cg=cg, accepted=accepted))
            if accepted:
                vector = proposed.detach()
                cost, gradient = problem.value_gradient(vector)
                history.append(cost)
                damping = max(1e-10, damping*.2)
                break
            damping *= 10.
        if not accepted:
            reason = "no_accepted_step"
            break
        if len(history) > 1 and abs(history[-1]-history[-2]) < 4*eps*max(1.,abs(initial)):
            reason = "roundoff_change"
            break
    if cost <= tolerance:
        reason = "physical_cost_tolerance"
    candidate[site:site+width] = [a.detach().clone() for a in problem.unpack(vector)]
    return dict(site=site, width=width, before=initial, after=cost, objective_history=history,
        iterations=len(history)-1, cg_iterations=sum(s["cg"]["iterations"] for s in steps),
        steps=steps, stop_reason=reason)


def memory_estimate(source, candidate, block_size=2, environment_cache_stride=0):
    size = source[0].element_size()
    cross = [int(x.shape[0])**2*int(y.shape[0])**2 for x,y in zip(source,candidate)]+[1]
    self_sizes = [int(y.shape[0])**4 for y in candidate]+[1]
    source_sizes = [int(x.shape[0])**4 for x in source]+[1]
    # Checkpoints plus the largest reconstructed block (conservative bound).
    stride = _cache_stride(len(source), environment_cache_stride)
    cuts = list(range(0, len(source), stride))+[len(source)]
    combined = [a+b for a,b in zip(cross,self_sizes)]
    block = max((sum(combined[a+1:b]) for a,b in zip(cuts,cuts[1:])), default=0)
    cache = size*(sum(combined[i] for i in cuts)+block)
    largest = max(cross+self_sizes+source_sizes)
    workspace = (24 if block_size == 2 else 16)*size*largest
    return dict(environment_cache_bytes=cache, estimated_workspace_bytes=workspace,
                estimated_total_bytes=cache+workspace,
                environment_cache_stride=stride,
                full_environment_cache_bytes=size*sum(combined),
                density_mpo_cores_materialized=False, jacobian_materialized=False)


@torch.no_grad()
def fit_physical_density_gpu(source, *, max_spatial, max_kraus, sweeps=1,
        local_iterations=8, cg_iterations=12, cg_tolerance=1e-3,
        tolerance=2e-6, jitter=.01, seed=2718, max_workspace_bytes=16*1024**3,
        block_size=0, environment_cache_stride=0, canonical_balance=True):
    """Local GN sweeps of full physical HS error on CPU/CUDA.

    block_size=0 automatically uses a two-site block if its workspace fits,
    or a one-site block otherwise. Both optimize the same full-state cost.
    environment_cache_stride=0 balances checkpoint and reconstruction memory;
    stride=1 keeps all environments. canonical_balance=False restores v1's
    scalar-only balancing for comparisons. Neither choice changes the target.
    """
    started = time.perf_counter()
    if block_size not in (0,1,2) or sweeps < 1 or local_iterations < 1 or cg_iterations < 1:
        raise ValueError("Require block_size 0/1/2 and positive iteration budgets")
    target = right_canonicalize_lpdo(source)
    candidate, initializer = compress_two_site_kraus(target,
        max_spatial=max_spatial, max_kraus=max_kraus, optimizer="direct",
        sweeps=1, local_iterations=0, relative_cutoff=0.)
    candidate = right_canonicalize_lpdo(candidate)
    baseline = [a.clone() for a in candidate]
    requested_block_size = block_size
    block_size = block_size or 2
    memory = memory_estimate(target, candidate, block_size, environment_cache_stride)
    if requested_block_size == 0 and memory["estimated_workspace_bytes"] > max_workspace_bytes:
        block_size = 1
        memory = memory_estimate(target, candidate, block_size, environment_cache_stride)
    if memory["estimated_workspace_bytes"] > max_workspace_bytes:
        raise MemoryError(f"Physical-density workspace {memory['estimated_workspace_bytes']} "
                          f"exceeds guard {max_workspace_bytes}")
    if target[0].is_cuda:
        free, _ = torch.cuda.mem_get_info(target[0].device)
        reclaimable = (torch.cuda.memory_reserved(target[0].device)
                       - torch.cuda.memory_allocated(target[0].device))
        if memory["estimated_total_bytes"] > .85*(free+reclaimable):
            raise MemoryError("Physical-density environments and workspace exceed available CUDA memory")
    purity = overlap(target,target)
    if not bool(torch.isfinite(purity)) or float(purity) <= 0.:
        raise FloatingPointError("Nonpositive target physical purity")
    first = float((overlap(candidate,candidate)-2*overlap(target,candidate))/purity+1.)
    initial_norm = first
    if first > tolerance and jitter:
        center = len(candidate)//2
        for i in range(center):
            _move_right(candidate,i)
        generator = torch.Generator(device=candidate[0].device).manual_seed(seed)
        noise = torch.randn(candidate[center].shape, dtype=candidate[0].dtype,
                            device=candidate[0].device, generator=generator)
        candidate[center] += jitter*torch.linalg.vector_norm(candidate[center])*noise/torch.linalg.vector_norm(noise)
        candidate = right_canonicalize_lpdo(candidate)
    records, history, error = [], [first], first
    sweep = -1
    for sweep in range(0 if first <= tolerance else sweeps):
        for direction in ("right", "left"):
            cache_self = SweepEnvironments(candidate,candidate,direction,environment_cache_stride)
            cache_cross = SweepEnvironments(target,candidate,direction,environment_cache_stride)
            running_self = _boundary(candidate[0])
            running_cross = _boundary(candidate[0])
            sites = (range(len(candidate)-block_size+1) if direction == "right"
                     else range(len(candidate)-block_size,-1,-1))
            for site in sites:
                stop = site+block_size
                envs = ((running_self,cache_self[stop],running_cross,cache_cross[stop])
                        if direction == "right" else
                        (cache_self[site],running_self,cache_cross[site],running_cross))
                event = _fit_pair(candidate,target,site,envs,purity,iterations=local_iterations,
                    cg_iterations=cg_iterations,cg_tolerance=cg_tolerance,tolerance=tolerance,
                    width=block_size,canonical_balance=canonical_balance)
                event.update(sweep=sweep+1,direction=direction)
                records.append(event)
                error = event["after"]
                history.append(error)
                if direction == "right" and site < len(candidate)-block_size:
                    _move_right(candidate,site)
                    running_self = left_transfer(running_self,candidate[site],candidate[site])
                    running_cross = left_transfer(running_cross,target[site],candidate[site])
                elif direction == "left" and site > 0:
                    last = stop-1
                    _move_left(candidate,last)
                    running_self = right_transfer(running_self,candidate[last],candidate[last])
                    running_cross = right_transfer(running_cross,target[last],candidate[last])
                if error <= tolerance:
                    break
            del cache_self,cache_cross,running_self,running_cross,envs
            if error <= tolerance:
                break
        if error <= tolerance:
            break
    candidate = right_canonicalize_lpdo(candidate)
    final = float((overlap(candidate,candidate)-2*overlap(target,candidate))/purity+1.)
    rollback = final > initial_norm+8*torch.finfo(candidate[0].real.dtype).eps
    if rollback:
        candidate,final = baseline,initial_norm
    if target[0].is_cuda:
        torch.cuda.synchronize(target[0].device)
    return candidate, dict(optimizer=ALGORITHM_VERSION,
        objective="full_physical_relative_squared_Hilbert_Schmidt", fixed_source=True,
        initial_relative_error=initial_norm, final_relative_error=final,
        target_purity=float(purity), relative_error_history=history,
        returned_initial=rollback, converged=final <= tolerance,
        sweeps_completed=sweep+1, pairs=records, initializer=initializer,
        local_iterations=sum(r["iterations"] for r in records),
        cg_iterations=sum(r["cg_iterations"] for r in records),
        jitter=jitter, seed=seed, requested_block_size=requested_block_size,
        block_size=block_size, memory=memory, canonical_balance=canonical_balance,
        runtime_seconds=time.perf_counter()-started)
