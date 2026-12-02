"""Value-free event-network topology plans; resolve tensor values on every call."""
import opt_einsum as oe


def layout(length,topology,gate,pair,absorb_embeddings):
    next_label=0
    def labels(n):
        nonlocal next_label
        result=list(range(next_label,next_label+n));next_label+=n;return result
    alpha=labels(length+1);beta=labels(length+1);physical=labels(length);q=labels(length)
    descriptors=[];indices=[];supports=[]
    def add(descriptor,ix,support):
        descriptors.append(descriptor);indices.append(ix);supports.append(support)
    for ix in (alpha[0],alpha[-1],beta[0],beta[-1]):add(('one',),[ix],[])
    for i in range(length):add(('source',i),[alpha[i],alpha[i+1],physical[i],q[i]],[i])
    last_touch={i:j for j,(kind,sites) in enumerate(topology) if kind=='unitary' for i in sites}
    embeddings={sites[0]:j for j,(kind,sites) in enumerate(topology) if kind=='embedding' and len(sites)==1}
    embedding_indices=[j for j,(kind,sites) in enumerate(topology) if kind=='embedding']
    tail=(len(embeddings)==length and len(embedding_indices)==length
          and min(embedding_indices)>max(last_touch.values()))
    absorbed=set();output=None
    for j,(kind,sites) in enumerate(topology):
        if kind=='embedding' and sites[0] in absorbed:continue
        new=labels(len(sites));ix=[q[i] for i in sites]+new
        if j==gate:output=ix
        else:
            local=tuple((i,embeddings[i]) for i in sites if last_touch.get(i)==j) if (
                absorb_embeddings and tail and kind=='unitary') else ()
            if local:
                bond=labels(1)[0]
                add(('factor',j,0,local),[q[sites[0]],new[0],bond],[sites[0]])
                add(('factor',j,1,local),[bond,q[sites[1]],new[1]],[sites[1]])
                absorbed.update(i for i,_ in local)
            else:add(('event',j),ix,sites)
        for i,n in zip(sites,new):q[i]=n
    for i in range(length):
        if pair is not None and i in (pair,pair+1):continue
        add(('candidate',i),[beta[i],beta[i+1],physical[i],q[i]],[i])
    if pair is not None:
        i=pair;output=[beta[i],physical[i],q[i],beta[i+2],physical[i+1],q[i+1]]
    output=[] if output is None else output
    equation=','.join(''.join(oe.get_symbol(i) for i in ix) for ix in indices)
    equation+='->'+''.join(oe.get_symbol(i) for i in output)
    return descriptors,indices,output,supports,equation
