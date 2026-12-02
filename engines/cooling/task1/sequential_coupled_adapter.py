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
