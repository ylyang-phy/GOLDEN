"""Independent finite-bond trajectories, with dense evolution used only for diagnostics."""
import json
from pathlib import Path
import time
import numpy as np
import torch


def write(path, data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def run(config, root, package, progress=None):
    settings=config['settings']; random=config['kind']=='random_circuits'
    s=settings if random else settings['parameters']
    method=s['method'] if random else settings['method']
    L,D,K=s['L'],s['D'],s['K'];device=settings.get('device','cpu')
    if str(device).startswith('cuda') and settings.get('cuda_memory_fraction'):
        torch.cuda.set_per_process_memory_fraction(settings['cuda_memory_fraction'])
    helper=__import__('benchmark' if config['engine'].startswith('random_simple') or method=='lc' else 'reference_helpers')
    density=helper.density;measure=helper.metrics
    if random:
        raw=np.load(package/'data/figure3/random_circuits/circuit.npz',allow_pickle=False)
        layers=[]
        for n in range(1,settings['layers']+1):
            layers.append(dict(singles=[torch.from_numpy(x.copy()) for x in raw[f'layer{n:03d}_singles']],bonds=[dict(site=int(i),name=str(name),gate=torch.from_numpy(g.copy())) for i,name,g in zip(raw[f'layer{n:03d}_bonds'],raw[f'layer{n:03d}_names'],raw[f'layer{n:03d}_gates'])]))
        ops=helper.kraus_operators('depolarizing',s['p'])
        initial=helper.product_zero(L);steps=len(layers)
    else:
        import channels
        physical=channels.setup(s)
        initial=channels.initial(s);steps=settings['steps']
        import local_disentangler as local
        import boundary_random_control as restarts
        local.optimize_pair=restarts.with_restarts
    checkpoint=root/'checkpoint.pt';rows=[];start=0;state=initial;exact=density(initial)
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        state,exact,rows,start=(saved[k] for k in ('cores','reference','rows','layer'))
    state=[a.to(device) for a in state]
    def cpu(cores):return [a.detach().cpu() for a in cores]
    for layer in range(start+1,steps+1):
        if (root/'STOP_REQUEST').exists():return
        clock=time.perf_counter()
        write(root/'status.json',dict(stage='running',layer=layer,completed_layers=layer-1))
        def update(event):
            if (root/'STOP_REQUEST').exists():raise InterruptedError('Resume from the last completed layer')
            write(root/'status.json',dict(stage='compression',layer=layer,completed_layers=layer-1,event=event))
        if random:
            gate=layers[layer-1];exact=helper.exact_layer(exact,gate,ops)
            own=helper.exact_layer(density(cpu(state)),gate,ops)
            padded=state if config['engine'].startswith('random_simple') or method=='lc' else [torch.nn.functional.pad(a,(0,max(0,K-a.shape[-1]))) for a in state]
            target=helper.target_layer(padded,gate,ops)
            torch.manual_seed(8241+100003*layer)
        else:
            torch.manual_seed(s['seed']+100003*layer);restarts.rng.manual_seed(s['seed']+100003*layer)
            exact=channels.exact(exact,s,physical,layer)
            own=channels.exact(density(cpu(state)),s,physical,layer)
            active={k:[v.to(device) for v in x] if isinstance(x,list) else x.to(device) if isinstance(x,torch.Tensor) else x for k,x in physical.items()}
            target=channels.target(state,s,active,layer)
        defect=float((density(cpu(target))-own).abs().max())
        if defect>1e-10:raise ValueError('Physical channel and target disagree')
        if not random and max(a.shape[1] for a in target)<=D and max(a.shape[-1] for a in target)<=K:
            out=target;info=dict(stop_reason='target_already_fits')
        elif method in ('global','global_depth4','simple_h1'):
            from lpdo_sim import CompressionOptions,compress
            cycles=settings.get('max_cycles',settings.get('cycles',100))
            for entry in settings.get('cycle_cap_schedule',[]):
                if layer>=entry['from_layer']:cycles=entry['cycles']
            opt=CompressionOptions(D=D,K=K,cycles=cycles,tolerance=1e-8 if random else 1e-10,
                workspace_gib=settings['workspace_gib'],seed=s['seed']+layer,max_auxiliary_bond=settings.get('max_auxiliary_bond',256),
                **({'mpu_periods':2} if method=='global_depth4' else {}))
            out,_,info=compress(target,opt,progress=update)
        elif method=='lc':
            from matched import local_svd
            out,info=local_svd(target,D,K)
            info['stop_reason']='local_svd'
        elif method in ('local8','ipd_fig3'):
            import local_disentangler as local
            sweeps=0 if method=='lc' else settings['sweeps'] if random else 8
            opt=local.Options(sweeps=sweeps,cg_maxiter=500,cg_gtol=1e-5,relative_svd_cutoff=1e-6,
                intermediate_bond_factor=1 if random else 2,plateau_relative_tolerance=1e-4,
                workspace_gib=settings['workspace_gib'])
            out,info=local.compress(target,D,K,options=opt,progress=update)
        elif method.startswith('global_sequential_coupled'):
            import tracked_ipd as ipd
            from sequential_initialization import collect
            from event_coupled_polar import fit
            events=[];h=settings['h']
            opt=ipd.Options(sweeps=h,workspace_gib=4,intermediate_bond_factor=1,plateau_relative_tolerance=1e-4)
            candidate,ipd_info=ipd.compress(target,D,K,options=opt,events=events,progress=update)
            initial,lifted,lifting=collect(target,candidate,events,D=D,K=K)
            out,_,info=fit(target,initial,lifted,D=D,max_passes=settings['max_cycles'],tolerance=1e-8,
                plateau_relative=1e-6,plateau_window=5,workspace_bytes=int(settings['workspace_gib']*2**30),progress=update)
            info.update(ipd=ipd_info,lifting=lifting)
        elif method in ('ipd2_h2','simple_h2'):
            from compressor import compress as initialized
            from simple_initialization import compress as simple
            function=simple if method=='simple_h2' else initialized
            kwargs=dict(progress=update,max_passes=settings['cycles'],workspace_gib=settings['workspace_gib'])
            if method=='simple_h2':kwargs['seed']=s['seed']+layer
            out,_,info=function(target,D,K,**kwargs)
        else:raise ValueError(method)
        values=measure(density(cpu(out)),exact)
        row=dict(layer=layer,method=method,**values,channel_target_max_error=defect,
            relative_cost=info.get('relative_cost'),stop_reason=info.get('stop_reason'),seconds=time.perf_counter()-clock)
        rows.append(row);state=out
        write(root/f'layer{layer:03d}_optimizer.json',info);write(root/'trajectory.json',rows)
        temp=checkpoint.with_suffix('.tmp');torch.save(dict(cores=cpu(state),reference=exact,rows=rows,layer=layer),temp);temp.replace(checkpoint)
        print(json.dumps(row),flush=True)
    write(root/'status.json',dict(stage='complete',completed_layers=steps))
