#!/usr/bin/env python3
"""List, plot, or run the manuscript's explicitly selected benchmarks."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE=Path(__file__).resolve().parent

def catalog():return json.loads((PACKAGE/'data/cases.json').read_text())

def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def configure_engine(name):
    engine=PACKAGE/'engines'/name
    shared=PACKAGE/'engines/_shared'
    sys.path[:0]=[str(base/suffix) for base in (engine,shared) for suffix in ('','common','code_clean','task1')]+[str(PACKAGE/'runners')]
    return engine

def simulation(args):
    if args.config:
        config=json.loads(Path(args.config).read_text())
    else:
        entry=next((x for x in catalog() if x['case_id']==args.case),None)
        if entry is None:raise ValueError('Unknown case; use list')
        config=json.loads((PACKAGE/entry['config']).read_text())
    settings=config['settings'];settings['device']=args.device or settings.get('device','cpu')
    settings['threads']=args.threads or settings.get('threads',settings.get('cpu_threads',1)) if config['kind'] in ('random_circuits','dephasing') else settings.get('threads',1)
    if config['kind'] not in ('random_circuits','dephasing'):settings.pop('threads',None)
    if args.threads and 'cpu_threads' in settings:settings['cpu_threads']=args.threads
    if args.limit is not None:
        if args.limit<1:raise ValueError('--limit must be positive')
        key='layers' if config['kind']=='random_circuits' else 'steps' if config['kind']=='dephasing' else 'collisions' if config['kind']=='gibbs' else 'rounds'
        settings[key]=min(settings[key],args.limit)
    if args.dry_run:
        print(json.dumps(config,indent=2));return
    if args.threads is not None and args.threads<1:raise ValueError('--threads must be positive')
    root=Path(args.output).resolve()
    if root==PACKAGE or PACKAGE/'data' in root.parents or PACKAGE/'engines' in root.parents:raise ValueError('Choose an output directory outside bundled data/code')
    if config['kind']=='gibbs' and settings['model']['alpha']==.25 and not args._engine:
        if (root/'requested_case.json').exists() and not args.resume:
            raise ValueError('Output already initialized; pass --resume')
        if args.resume and not (root/'requested_case.json').exists():
            raise ValueError('No saved run to resume')
        if (root/'requested_case.json').exists() and json.loads((root/'requested_case.json').read_text())!=config:
            raise ValueError('Configuration changed on resume')
        stages=[('gibbs_initial',5),('gibbs_prefix',40),('gibbs',settings['collisions'])]
        for engine_name,end in stages:
            end=min(end,settings['collisions'])
            status=root/'seed_2718/status.json'
            done=json.loads(status.read_text()).get('completed_collisions',0) if status.exists() else 0
            if done>=end:continue
            selection=['--config',str(Path(args.config).resolve())] if args.config else ['--case',args.case]
            argv=[sys.executable,str(__file__),'run',*selection,'--output',str(root),'--_engine',engine_name,'--_stop-after-round',str(end)]
            for key in ('device','threads','limit'):
                value=getattr(args,key)
                if value is not None:argv+=['--'+key,str(value)]
            if (root/'requested_case.json').exists():argv+=['--resume']
            subprocess.run(argv,check=True)
            if (root/'STOP_REQUEST').exists():break
            if not status.exists() or json.loads(status.read_text()).get('completed_collisions',0)<end:
                raise RuntimeError('Gibbs stage stopped before its source handoff boundary; inspect status and resume')
        return
    engine=configure_engine(args._engine or config['engine'])
    root.mkdir(parents=True,exist_ok=True)
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config_path=root/'requested_case.json'
        if config_path.exists():
            if not args.resume:raise ValueError('Output already initialized; pass --resume')
            if json.loads(config_path.read_text())!=config:raise ValueError('Configuration changed on resume')
        else:
            if args.resume:raise ValueError('No saved run to resume')
            if any(x.name!='worker.lock' for x in root.iterdir()):raise ValueError('Fresh output directory must be empty')
            atomic(config_path,config)
        atomic(root/'settings.json',settings)
        if config['kind'] in ('cooling','interacting'):atomic(root/'METHOD.json',config['method'])
        hashes=json.loads((engine/'source_hashes.json').read_text())
        implementation={}
        dependencies=[engine,PACKAGE/'engines/_shared']
        if config['kind'] in ('cooling','interacting'):dependencies.append(PACKAGE/'engines/coupled_gpu')
        for dependency in dependencies:
            for name,digest in json.loads((dependency/'source_hashes.json').read_text()).items():
                path=dependency/name
                if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Source hash mismatch: '+str(path))
                implementation[str(path.relative_to(PACKAGE))]=digest
        for path in [Path(__file__),PACKAGE/'runners/local_channels.py']:
            implementation[str(path.relative_to(PACKAGE))]=hashlib.sha256(path.read_bytes()).hexdigest()
        implementation_path=root/'IMPLEMENTATION.json'
        if implementation_path.exists() and json.loads(implementation_path.read_text())!=implementation and not args._engine:
            raise ValueError('Packaged implementation changed on resume')
        atomic(implementation_path,implementation)
        previous=root/'SOURCE_SNAPSHOT.json'
        if previous.exists() and json.loads(previous.read_text())!=hashes:
            if not args._engine:raise ValueError('Source changed on resume')
            status=json.loads((root/'seed_2718/status.json').read_text())
            allowed_boundary={'gibbs_prefix':5,'gibbs':40}
            if status['completed_collisions']!=allowed_boundary.get(args._engine):raise ValueError('Incorrect Gibbs source handoff boundary')
            atomic(root/'source_history'/f'after_round{status["completed_collisions"]}.json',json.loads(previous.read_text()))
        atomic(previous,hashes)
        os.environ.setdefault('NUMBA_CACHE_DIR',str(root/'.numba_cache'))
        os.environ.setdefault('MPLCONFIGDIR',str(root/'.matplotlib'))
        import torch
        torch.set_num_threads(args.threads or settings.get('threads',settings.get('cpu_threads',1)))
        if config['kind'] in ('random_circuits','dephasing'):
            from local_channels import run
            run(config,root,PACKAGE)
        elif config['kind'] in ('cooling','density_mpo'):
            atomic(root/'benchmark.json',config['benchmark'])
            if not (root/'reference/reference.json').exists():
                from task1.majorana_bulk import build_reference
                build_reference(root)
            if config['kind']=='cooling':
                atomic(root/'compression_options.json',config['compression_options'])
                from task1.run_local_disentangler_cooling import run
            else:
                from task1.run_fermionic_density_mpo import run
            run(root)
        elif config['kind']=='interacting':
            atomic(root/'comparison_reference.json',config['comparison_reference'])
            from task1.run_weak_xxz_cooling import run
            run(root)
        else:
            from task1 import run_gibbs_bath_l40 as driver
            if args._stop_after_round and args._stop_after_round<settings['collisions']:
                original=driver.run_schedule
                def schedule(run_root,*values,completed=None,**kwargs):
                    def boundary():
                        if completed:completed()
                        if run_root==root:
                            status=json.loads((root/'seed_2718/status.json').read_text())
                            if status['completed_collisions']>=args._stop_after_round:raise driver.PauseRequested()
                    return original(run_root,*values,completed=boundary,**kwargs)
                driver.run_schedule=schedule
            driver.run(root)

def ground_reference(args):
    entry=next(c for c in catalog() if c['case_id']==args.case)
    if entry['kind']!='interacting':raise ValueError('Use an interacting case for this DMRG reference command')
    configure_engine(entry['engine'])
    from lpdo.portable import Settings,bulk_config
    from lpdo.system_model import find_ground_state
    from threadpoolctl import threadpool_limits
    config=json.loads((PACKAGE/entry['config']).read_text())
    settings=Settings(**dict(config['settings'],device='cpu'))
    with threadpool_limits(limits=args.threads):result=find_ground_state(bulk_config(settings))
    atomic(Path(args.output).resolve(),dict(energy=result.energy,variance=result.variance,
        converged=result.converged,sweep_energies=result.sweep_energies.tolist(),settings=config['settings']))

# Manuscript data figures: Fig. 3 (noisy channels), 4 (cooling) and 5 (Gibbs preparation).
# Each script writes a raw Matplotlib PDF; restyle_plots.py then applies the manuscript styling.
PLOT_SCRIPTS={'noisy_channels':'figure3/noisy_channels.py','cooling':'figure4/cooling.py','gibbs':'figure5/gibbs.py'}
FIGURE_NAMES={'noisy_channels':'noisy_channels','cooling':'cooling','gibbs':'gibbs_preparation'}

def plots(args):
    dest=Path(args.output).resolve();raw=dest/'raw';raw.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'GOLDEN_FIGURE_OUTPUT':str(raw),'PYTHONDONTWRITEBYTECODE':'1'}
    names=list(PLOT_SCRIPTS) if args.figure=='all' else [args.figure]
    for name in names:subprocess.run([sys.executable,str(PACKAGE/'data'/PLOT_SCRIPTS[name])],env=env,check=True)
    if args.raw:print(raw);return
    subprocess.run([sys.executable,str(PACKAGE/'data/style/restyle_plots.py'),'--input',str(raw),'--output',str(dest),
                    *[FIGURE_NAMES[n] for n in names]],env=env,check=True)
    print(dest)

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list')
    p=sub.add_parser('plot');p.add_argument('--figure',choices=['all',*PLOT_SCRIPTS],default='all');p.add_argument('--output',default='outputs/figures');p.add_argument('--raw',action='store_true',help='Skip the manuscript restyling step')
    p=sub.add_parser('ground-reference');p.add_argument('--case',required=True);p.add_argument('--output',required=True);p.add_argument('--threads',type=int,default=1)
    p=sub.add_parser('run');choice=p.add_mutually_exclusive_group(required=True);choice.add_argument('--case');choice.add_argument('--config',help='A copy of a complete case JSON, with your own parameter changes');p.add_argument('--output',required=True);p.add_argument('--device');p.add_argument('--threads',type=int);p.add_argument('--limit',type=int,help='Shorten the layer/round horizon, leaving optimizer settings unchanged');p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--_engine',help=argparse.SUPPRESS);p.add_argument('--_stop-after-round',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.command=='list':
        panels={'random_circuits':'3(a,c)','dephasing':'3(b,d)','free_fermion':'4(a,b)','interacting':'4(c,d)','gibbs':'5'}
        for c in catalog():print(f"Fig. {panels[c['group']]}  {c['case_id']}")
    elif args.command=='plot':plots(args)
    elif args.command=='ground-reference':ground_reference(args)
    else:simulation(args)

if __name__=='__main__':main()
