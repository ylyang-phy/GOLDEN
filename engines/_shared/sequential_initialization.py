"""Collect the IPD isometry into sequential full-space gates and local E.

Events act on the right: A -> A G1 E1 G2 E2. For an accumulated local
embedding F, lift the next pair gate g as F g F^dagger + I - F F^dagger.
Then F g = lifted_g F, so the ordered isometry is preserved exactly while
all local embeddings are moved to the final product E.
"""
import math
import torch
from event_polar import certificate, output_dimensions, pad_spatial


@torch.no_grad()
def collect(source, candidate, events, *, D, K):
    dimensions=[a.shape[-1] for a in source]
    embeddings=[torch.eye(q,dtype=source[0].dtype,device=source[0].device) for q in dimensions]
    lifted=[]
    for event in events:
        sites=event['sites'];tensor=event['tensor']
        if event['kind']=='embedding':
            assert len(sites)==1
            i=sites[0];assert embeddings[i].shape[1]==tensor.shape[0]
            embeddings[i]=embeddings[i]@tensor
        else:
            assert event['kind']=='unitary' and len(sites)==2 and sites[1]==sites[0]+1
            i,j=sites;f=torch.kron(embeddings[i].contiguous(),embeddings[j].contiguous())
            small=tensor.reshape(f.shape[1],f.shape[1])
            eye=torch.eye(f.shape[0],dtype=f.dtype,device=f.device)
            small_eye=torch.eye(f.shape[1],dtype=f.dtype,device=f.device)
            gate=eye+f@(small-small_eye)@f.mH
            q,r=dimensions[i],dimensions[j]
            lifted.append(dict(kind='unitary',sites=list(sites),tensor=gate.reshape(q,r,q,r)))
    old_dimensions=output_dimensions(source,events)
    assert old_dimensions==[a.shape[-1] for a in candidate]
    padded=[]
    for i,(a,e) in enumerate(zip(candidate,embeddings)):
        target_k=min(K,dimensions[i]);old_k=a.shape[-1]
        assert old_k<=target_k and e.shape[1]==old_k
        if old_k<target_k:
            # Append orthogonal columns without rotating the existing columns.
            q,_=torch.linalg.qr(e,mode='complete')
            e=torch.cat((e,q[:,old_k:target_k]),dim=1)
        b=torch.nn.functional.pad(a,(0,target_k-old_k))
        padded.append(b)
        lifted.append(dict(kind='embedding',sites=[i],tensor=e))
    padded=pad_spatial(padded,D)
    cert=certificate(lifted)
    assert cert['global_operator_defect_bound']<1e-8,cert
    return padded,lifted,dict(
        unitary_bonds=[e['sites'][0] for e in lifted if e['kind']=='unitary'],
        original_event_count=len(events),collected_event_count=len(lifted),
        local_embedding_count=len(source),original_output_dimensions=old_dimensions,
        padded_output_dimensions=[a.shape[-1] for a in padded],
        lifting_rule='F g F^dagger + I - F F^dagger',
        full_space_unitaries=True,local_embeddings_from_IPD=True,certificate=cert)
