import sys,json,hashlib
from pathlib import Path
COMMON=Path(__file__).resolve().parents[2]/'coupled_gpu'
sys.path.insert(0,str(COMMON))
from compressor import compress as new_compress
from tracked_ipd import Options
def check_common():
    for name,digest in json.loads((COMMON/'source_hashes.json').read_text()).items():
        assert hashlib.sha256((COMMON/name).read_bytes()).hexdigest()==digest,name
def compress(source,D,K,options=None,progress=None,checkpoint=None,resume=None):
    check_common()
    if resume is not None:raise ValueError('Resume compression from the saved exact pretrace target')
    out,events,info=new_compress(source,D,K,progress=progress,workspace_gib=32.)
    return out,info

def compress_joint(joint,old_parities,settings,progress=None):
    from types import SimpleNamespace
    from task1.fermionic_bulk import fermionic_fold
    check_common();source=fermionic_fold(joint)
    out,events,info=new_compress(source,settings.D,settings.K,progress=progress,workspace_gib=32.)
    gates=[e for e in events if e['kind']=='unitary']
    circuit=SimpleNamespace(gates=[e['tensor'] for e in gates],bonds=[e['sites'][0] for e in gates],
                            embeddings=[e['tensor'] for e in events if e['kind']=='embedding'])
    info.update(target_basis='Exact physical fermionic fold; no parity labels assumed',source_truncated=False)
    return out,circuit,None,info
