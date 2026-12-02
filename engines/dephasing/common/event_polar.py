"""Exact global polar/ALS on the complete IPD auxiliary event network.

Each event acts on the RIGHT of the purification matrix: A -> A W.
Pair unitaries and intervening rectangular embeddings are retained in order.
The original A is never projected or replaced by the IPD approximation.
No dense purification, density, or global auxiliary isometry is constructed.
"""
from robust_linalg import svd as robust_svd
import copy
import math
import time
from functools import lru_cache
import numpy as np
import opt_einsum as oe
from opt_einsum.path_random import RandomGreedy
import torch
from strip_contraction import path_for
from contraction_cache import ExactTreeCache
from streamed_einsum import contract as streamed_contract
from memory_safety import allocation_scope
from network_layout import layout as network_layout

from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared
from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right
from tracked_ipd import pair_tensor, split_pair


@lru_cache(maxsize=512)
def execution_path(equation,shapes,indices,output,supports,L,center,workspace_bytes):
    """Share value-independent paths across compression calls, under a bound."""
    plans=[]
    strip=path_for(indices,shapes,output,supports,L,center)
    plans.append(oe.contract_path(equation,*shapes,shapes=True,optimize=strip))
    for optimizer in ('greedy',RandomGreedy(max_repeats=32,max_time=.3,minimize='flops')):
        plans.append(oe.contract_path(equation,*shapes,shapes=True,optimize=optimizer))
    allowed=[p for p in plans if int(p[1].largest_intermediate)*16*3<=workspace_bytes]
    if not allowed:
        plans.append(oe.contract_path(equation,*shapes,shapes=True,
            optimize=RandomGreedy(max_repeats=64,max_time=.7,minimize='size')))
        allowed=[p for p in plans if int(p[1].largest_intermediate)*16*3<=workspace_bytes]
    if not allowed:
        smallest=min(int(p[1].largest_intermediate) for p in plans)
        raise MemoryError(f'Exact event contraction needs estimated {smallest*16*3/2**30:.2f} GiB, above guard')
    path,info=min(allowed,key=lambda p:p[1].opt_cost)
    return path,int(info.largest_intermediate),float(info.opt_cost)


def certificate(events):
    defects=[]
    for event in events:
        tensor=event['tensor']
        n=len(event['sites'])
        matrix=tensor.reshape(math.prod(tensor.shape[:n]),-1)
        defect=float(torch.linalg.matrix_norm(matrix.mH@matrix-torch.eye(
            matrix.shape[1],dtype=matrix.dtype,device=matrix.device)))
        defects.append(defect)
    return dict(maximum_factor_defect=max(defects,default=0.),
        global_operator_defect_bound=math.expm1(sum(math.log1p(x) for x in defects)),
        unitary_factors=sum(e['kind']=='unitary' for e in events),
        embedding_factors=sum(e['kind']=='embedding' for e in events))


def output_dimensions(source,events):
    dimensions=[a.shape[-1] for a in source]
    for event in events:
        n=len(event['sites']);shape=event['tensor'].shape
        assert tuple(dimensions[i] for i in event['sites'])==shape[:n]
        for i,q in zip(event['sites'],shape[n:]):dimensions[i]=q
    return dimensions


@torch.no_grad()
def pad_spatial(cores,D):
    cores=[a.clone() for a in cores]
    # Remove redundant boundary dimensions left by the final Kraus SVD.
    for i in range(len(cores)-1,0,-1):_move_left(cores,i)
    for i in range(len(cores)-1):_move_right(cores,i)
    local=[a.shape[2]*a.shape[3] for a in cores];L=len(cores)
    left=[1];right=[1]*(L+1)
    for q in local:left.append(min(D,left[-1]*q))
    for i in reversed(range(L)):right[i]=min(D,right[i+1]*local[i])
    caps=[min(a,b) for a,b in zip(left,right)]
    out=[]
    for i,a in enumerate(cores):
        b=a.new_zeros(caps[i],caps[i+1],*a.shape[2:])
        assert a.shape[0]<=b.shape[0] and a.shape[1]<=b.shape[1]
        b[:a.shape[0],:a.shape[1]]=a
        out.append(b)
    center=L//2
    for i in range(L-1,center,-1):_move_left(out,i)
    for i in range(center):_move_right(out,i)
    return out


class EventContraction:
    """Cached exact contraction paths; no intermediate tensor truncation."""
    def __init__(self,workspace_bytes=4*2**30,*,absorb_embeddings=True):
        self.cache={};self.workspace_bytes=workspace_bytes
        self.path_seconds=0.;self.contraction_seconds=0.;self.calls=0
        self.max_intermediate_elements=0;self.paths=[]
        self.tree_cache=ExactTreeCache();self.one=None
        self.absorb_embeddings=absorb_embeddings;self.factor_cache={}
        self.layouts={}

    def embedded_factors(self,j,event,local_embeddings):
        """Exact QR factorization after absorbing each final local embedding.

        A last-row gate with one compressed output has spatial operator rank
        at most Q*K, rather than Q^2. No singular values are discarded.
        The original full unitary remains the optimized variable.
        """
        tensor=event['tensor'];sites=event['sites']
        key=(self.tree_cache.leaf(tensor)[0],tuple(
            (site,self.tree_cache.leaf(e)[0]) for site,e in local_embeddings))
        if j in self.factor_cache and self.factor_cache[j][0]==key:
            return self.factor_cache[j][1]
        for site,embedding in local_embeddings:
            axis=2+sites.index(site)
            tensor=torch.tensordot(tensor,embedding,dims=([axis],[0])).movedim(-1,axis)
        a,b,c,d=tensor.shape
        matrix=tensor.permute(0,2,1,3).reshape(a*c,b*d)
        if matrix.shape[0]>=matrix.shape[1]:left,right=torch.linalg.qr(matrix,mode='reduced')
        else:
            q,r=torch.linalg.qr(matrix.mH,mode='reduced');left,right=r.mH,q.mH
        rank=left.shape[1]
        factors=(left.reshape(a,c,rank),right.reshape(rank,b,d))
        self.factor_cache[j]=(key,factors)
        return factors

    def contract(self,arrays,indices,output,equation=None):
        if equation is None:
            equation=','.join(''.join(oe.get_symbol(i) for i in ix) for ix in indices)
            equation+='->'+''.join(oe.get_symbol(i) for i in output)
        shapes=tuple(tuple(a.shape) for a in arrays)
        key=(equation,shapes)
        if key not in self.cache:
            started=time.perf_counter()
            path,largest,flops=execution_path(equation,shapes,tuple(tuple(x) for x in indices),
                tuple(output),tuple(tuple(x) for x in self._supports),self._L,self._center,self.workspace_bytes)
            self.cache[key]=path
            self.path_seconds+=time.perf_counter()-started
            self.max_intermediate_elements=max(self.max_intermediate_elements,largest)
            self.paths.append(dict(nodes=len(arrays),output_shape=[
                next(a.shape[ix.index(i)] for a,ix in zip(arrays,indices) if i in ix) for i in output],
                largest_intermediate_elements=largest,flops=flops))
        started=time.perf_counter()
        with allocation_scope(arrays[0].device):
            if self._L>=12:
                result=self.tree_cache.contract(equation,arrays,self.cache[key],self.workspace_bytes,streamed_contract,
                                               supports=self._supports,center=self._center)
            else:
                result=streamed_contract(equation,arrays,self.cache[key],self.workspace_bytes)
        self.contraction_seconds+=time.perf_counter()-started;self.calls+=1
        return result

    def network(self,source,candidate,events,*,gate=None,pair=None):
        """Resolve cached topology against current, mutation-checked tensors."""
        L=len(source)
        topology=tuple((e['kind'],tuple(e['sites'])) for e in events)
        key=(L,topology,gate,pair,self.absorb_embeddings)
        if key not in self.layouts:
            self.layouts[key]=network_layout(*key)
        descriptors,indices,output,supports,equation=self.layouts[key]
        if self.one is None:self.one=source[0].new_ones(1)
        factors={};arrays=[]
        for spec in descriptors:
            kind=spec[0]
            if kind=='source':arrays.append(source[spec[1]])
            elif kind=='candidate':arrays.append(candidate[spec[1]].conj())
            elif kind=='event':arrays.append(events[spec[1]]['tensor'])
            elif kind=='one':arrays.append(self.one)
            else:
                _,j,side,local=spec
                if j not in factors:
                    factors[j]=self.embedded_factors(j,events[j],[(i,events[k]['tensor']) for i,k in local])
                arrays.append(factors[j][side])
        self._supports=supports;self._L=L
        self._center=pair if pair is not None else events[gate]['sites'][0] if gate is not None else L//2-1
        return self.contract(arrays,indices,output,equation)

    def network_uncached(self,source,candidate,events,*,gate=None,pair=None):
        """<B|A W>, or its linear coefficient with a gate/B-pair removed."""
        next_label=0
        def labels(n):
            nonlocal next_label
            result=list(range(next_label,next_label+n));next_label+=n;return result
        L=len(source);alpha=labels(L+1);beta=labels(L+1);physical=labels(L)
        q=labels(L);arrays=[];indices=[];supports=[]
        for index in (alpha[0],alpha[-1],beta[0],beta[-1]):
            if self.one is None:self.one=source[0].new_ones(1)
            arrays.append(self.one);indices.append([index]);supports.append([])
        for i,a in enumerate(source):
            arrays.append(a);indices.append([alpha[i],alpha[i+1],physical[i],q[i]]);supports.append([i])
        output=None
        last_touch={i:j for j,e in enumerate(events) if e['kind']=='unitary' for i in e['sites']}
        embeddings={e['sites'][0]:e['tensor'] for e in events if e['kind']=='embedding' and len(e['sites'])==1}
        embedding_indices=[j for j,e in enumerate(events) if e['kind']=='embedding']
        tail_embeddings=(len(embeddings)==L and len(embedding_indices)==L
                         and min(embedding_indices)>max(last_touch.values()))
        absorbed=set()
        for j,event in enumerate(events):
            if event['kind']=='embedding' and event['sites'][0] in absorbed:continue
            sites=event['sites'];new=labels(len(sites));ix=[q[i] for i in sites]+new
            if j==gate:output=ix
            else:
                local=[(i,embeddings[i]) for i in sites if last_touch.get(i)==j] if (
                    self.absorb_embeddings and tail_embeddings and event['kind']=='unitary') else []
                if local:
                    left,right=self.embedded_factors(j,event,local);bond=labels(1)[0]
                    arrays.extend((left,right));indices.extend(([q[sites[0]],new[0],bond],[bond,q[sites[1]],new[1]]))
                    supports.extend(([sites[0]],[sites[1]]));absorbed.update(i for i,_ in local)
                else:arrays.append(event['tensor']);indices.append(ix);supports.append(sites)
            for i,n in zip(sites,new):q[i]=n
        for i,b in enumerate(candidate):
            if pair is not None and i in (pair,pair+1):continue
            arrays.append(b.conj());indices.append([beta[i],beta[i+1],physical[i],q[i]]);supports.append([i])
        if pair is not None:
            i=pair;output=[beta[i],physical[i],q[i],beta[i+2],physical[i+1],q[i+1]]
        self._supports=supports;self._L=L
        self._center=pair if pair is not None else events[gate]['sites'][0] if gate is not None else L//2-1
        return self.contract(arrays,indices,[] if output is None else output)


def bounded_contract(equation,arrays,path,workspace_bytes,device=None):
    """Execute binary contractions, spilling idle large intermediates if needed.

    This only changes storage. All sums and tensor ranks remain exact. Input
    tensors are never moved or modified in place; cached source cores remain
    on their original device. The host holds only inactive intermediates.
    """
    device=arrays[0].device if device is None else device
    if device.type!='cuda':
        return oe.contract(equation,*arrays,optimize=path,backend='torch')
    operands,contractions=oe.contract_path(equation,*arrays,optimize=path,einsum_call=True)
    def size(t):return t.numel()*t.element_size()
    for positions,_,eq,_,_ in contractions:
        selected=[operands[i] for i in positions]
        inputs,result=eq.split('->');dims={c:n for term,t in zip(inputs.split(','),selected) for c,n in zip(term,t.shape)}
        output_bytes=math.prod(dims[c] for c in result)*arrays[0].element_size()
        # Budget the result, possible contiguous copies, and input transfers.
        selected_bytes=sum(size(t) for t in selected)
        required=output_bytes+selected_bytes+sum(size(t) for t in selected if not t.is_cuda)+256*2**20
        for i in sorted((i for i in range(len(operands)) if i not in positions),
                        key=lambda i:size(operands[i]),reverse=True):
            allocated=torch.cuda.memory_allocated(device)
            if allocated+required<=workspace_bytes:break
            if operands[i].is_cuda and size(operands[i])>=2**20:
                operands[i]=operands[i].cpu()
        if torch.cuda.memory_allocated(device)+required>workspace_bytes:
            torch.cuda.empty_cache()
        if selected_bytes*2+output_bytes>workspace_bytes*.8 and len(selected)==2:
            # Tiling an internal summation index avoids full-size contiguous
            # copies of both large operands. Host copies are lossless.
            terms=inputs.split(',')
            common=(set(terms[0])&set(terms[1]))-set(result)
            summed=bool(common)
            choices=common or set(result)
            label=max(choices,key=lambda c:sum(size(t) for term,t in zip(terms,selected) if c in term)*dims[c])
            axis=[t.index(label) if label in t else None for t in terms]
            selected=[t.cpu() for t in selected]
            for pos,t in zip(positions,selected):operands[pos]=t
            torch.cuda.empty_cache()
            out=torch.zeros(tuple(dims[c] for c in result),dtype=arrays[0].dtype,device=device)
            per_element=sum(size(t)//dims[label] if ax is not None else size(t) for t,ax in zip(selected,axis))
            chunk=max(1,min(dims[label],int((workspace_bytes-2*output_bytes-512*2**20)/max(1,4*per_element))))
            for start in range(0,dims[label],chunk):
                count=min(chunk,dims[label]-start)
                pieces=[(t.narrow(ax,start,count) if ax is not None else t).to(device) for t,ax in zip(selected,axis)]
                tile=oe.contract(eq,*pieces,optimize='greedy',backend='torch')
                if summed:out.add_(tile)
                else:out.narrow(result.index(label),start,count).copy_(tile)
                del tile
                del pieces
        else:
            selected=[t.to(device) for t in selected]
            out=oe.contract(eq,*selected,optimize='greedy',backend='torch')
        for i in sorted(positions,reverse=True):operands.pop(i)
        operands.append(out)
        del selected,out
    assert len(operands)==1
    return operands[0]


@torch.no_grad()
def fit(source,initial,events,*,D=32,cycles=100,tolerance=1e-8,
        plateau_relative=1e-6,plateau_window=5,workspace_bytes=4*2**30,
        progress=None,checkpoint=None,alignment_passes=10):
    started=time.perf_counter();target=[a.detach().clone() for a in source]
    b=pad_spatial(initial,D);events=copy.deepcopy(events)
    assert output_dimensions(target,events)==[a.shape[-1] for a in b]
    cert=certificate(events);assert cert['global_operator_defect_bound']<1e-8,cert
    engine=EventContraction(workspace_bytes)
    na=float(norm_squared(target));nb=float(norm_squared(b))
    z=complex(engine.network(target,b,events))
    original_initial_cost=max(0.,(na+nb-2*z.real)/na)
    # All retained IPD tensors and gates initialize the fit; no initial reset.
    scale=1.+0.j  # Preserve the normalized IPD B during the fixed-B stage.
    records=[];cycle_losses=[];plateau_checks=[];gate_events=[];best=None
    gate_seconds=als_seconds=0.;reason='cycle_limit';completed=0
    bond_caps=[a.shape[1] for a in b[:-1]]
    selected=[i for i,e in enumerate(events) if e['kind']=='unitary']

    def evaluate(stage,cycle):
        nonlocal best
        nb=float(norm_squared(b));z=complex(engine.network(target,b,events))
        raw=(na+nb-2*z.real)/na
        if not math.isfinite(raw) or raw < -1e-9:raise FloatingPointError(f'Invalid loss: {raw}')
        loss=max(0.,raw)
        if records and loss>records[-1]['relative_cost']+1e-9:
            raise FloatingPointError(f'Objective increased from {records[-1]["relative_cost"]} to {loss}')
        if best is None or loss<best['relative_cost']:
            best=dict(relative_cost=loss,cores=[a.clone() for a in b],events=copy.deepcopy(events),
                      norm_squared=nb,overlap=z,cycle=cycle,stage=stage)
        row=dict(stage=stage,cycle=cycle,relative_cost=loss,best_relative_cost=best['relative_cost'],
                 seconds=time.perf_counter()-started)
        records.append(row)
        if progress:progress(row)
        return loss

    def gate_pass(index,stage):
        nonlocal gate_seconds
        t=time.perf_counter()
        for j in (selected if index%2 else selected[::-1]):
            event=events[j];shape=event['tensor'].shape;n=len(event['sites'])
            env=engine.network(target,b,events,gate=j)
            h=env.conj().reshape(math.prod(shape[:n]),-1)
            u,s,vh=robust_svd(h,full_matrices=False)
            old=event['tensor'];updated=(u@vh).reshape(shape)
            old_overlap=float((env*old).sum().real);new_overlap=float((env*updated).sum().real)
            if new_overlap<old_overlap-1e-10:raise FloatingPointError('Polar gate descent failed')
            event['tensor']=updated
            gate_events.append(dict(stage=stage,pass_index=index,event=j,bond=event['sites'][0],
                                    overlap_before=old_overlap,overlap_after=new_overlap))
            if progress:progress(dict(stage=stage+'_gate',cycle=index,event=j,
                                      bond=event['sites'][0],seconds=time.perf_counter()-started))
        gate_seconds+=time.perf_counter()-t

    value=evaluate('initial',0)
    fixed_before=[a.clone() for a in b];alignment_records=[value];alignment_checks=[]
    alignment_started=time.perf_counter();alignment_count=0;alignment_reason='pass_limit'
    for index in range(1,alignment_passes+1):
        if value<=tolerance:alignment_reason='target_tolerance';break
        gate_pass(index,'u_alignment');alignment_count=index
        value=evaluate('u_alignment',index);alignment_records.append(value)
        if value<=tolerance:alignment_reason='target_tolerance';break
        if index>=plateau_window:
            old=alignment_records[-plateau_window-1]
            improvement=(old-value)/old if old>0 else 0.
            alignment_checks.append(dict(pass_index=index,relative_improvement=improvement))
            if improvement<plateau_relative:alignment_reason='relative_plateau';break
    assert all(torch.equal(a,c) for a,c in zip(b,fixed_before))
    alignment=dict(passes=alignment_count,max_passes=alignment_passes,
        initial_relative_cost=alignment_records[0],final_relative_cost=value,
        B_unchanged=True,gate_updates=alignment_count*len(selected),stop_reason=alignment_reason,
        loss_history=alignment_records,plateau_checks=alignment_checks,
        seconds=time.perf_counter()-alignment_started)
    cycle_losses.append(value)
    for cycle in range(1,cycles+1):
        if value<=tolerance:reason='target_tolerance';break
        gate_pass(cycle,'alternating_polar')
        value=evaluate('polar_gate_pass',cycle)
        if value<=tolerance:reason='target_tolerance';break
        t=time.perf_counter()
        for forward in (True,False):
            if forward:
                for i in range(len(b)-1,0,-1):_move_left(b,i)
                order=range(len(b)-1)
            else:
                for i in range(len(b)-1):_move_right(b,i)
                order=range(len(b)-2,-1,-1)
            for i in order:
                rhs=engine.network(target,b,events,pair=i)
                b[i],b[i+1],discard=split_pair(rhs,bond_caps[i],0.,forward)
                if progress:progress(dict(stage='candidate_pair',cycle=cycle,bond=i,
                    forward=forward,discarded_weight=discard,seconds=time.perf_counter()-started))
        als_seconds+=time.perf_counter()-t;completed=cycle
        value=evaluate('candidate_als',cycle);cycle_losses.append(value)
        if checkpoint:checkpoint(dict(cycle=cycle,best=best,records=records))
        if value<=tolerance:reason='target_tolerance';break
        if cycle>=plateau_window:
            old=cycle_losses[-plateau_window-1]
            improvement=(old-best['relative_cost'])/old if old>0 else 0.
            plateau_checks.append(dict(cycle=cycle,relative_improvement=improvement))
            if improvement<plateau_relative:reason='relative_plateau';break
    b=best['cores'];events=best['events'];b[0]/=math.sqrt(float(norm_squared(b)))
    info=dict(method='IPD_isometry_initialized_global_polar',
        original_initial_relative_cost=original_initial_cost,initial_relative_cost=records[0]['relative_cost'],
        initial_scalar=[scale.real,scale.imag],relative_cost=best['relative_cost'],
        cycles_completed=completed,stop_reason=reason,records=records,plateau_checks=plateau_checks,
        u_alignment=alignment,initial_B_preserved_during_alignment=True,
        gate_events=gate_events,certificate=certificate(events),
        global_target_unchanged=all(torch.equal(a,c) for a,c in zip(source,target)),
        global_max_cycles=cycles,plateau_relative=plateau_relative,plateau_window=plateau_window,
        gate_seconds=gate_seconds,als_seconds=als_seconds,seconds=time.perf_counter()-started,
        path_seconds=engine.path_seconds,contraction_seconds=engine.contraction_seconds,
        contraction_calls=engine.calls,contraction_paths=engine.paths,
        maximum_intermediate_elements=engine.max_intermediate_elements,
        initial_norm_squared=nb,retained_auxiliary_layout='sequential IPD gates lifted to full auxiliary spaces, followed by fixed product embeddings',
        final_K_profile=[a.shape[-1] for a in b],optimized_unitary_count=len(selected))
    return b,events,info
