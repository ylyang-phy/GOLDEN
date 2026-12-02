"""Bound storage of newly generated cooling tensors; retain all diagnostics."""
from pathlib import Path
import json
import time


def complete_channel(root,directory):
    root=Path(root);directory=Path(directory)
    assert (root/'METHOD.json').is_file()
    marker=directory/'complete.json';tmp=marker.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(completed=True,channel=int(directory.name.split('_')[0]),
        checkpoint_retention='latest two completed channels',updated_unix=time.time()),indent=2)+'\n');tmp.replace(marker)
    completed=sorted(p for p in (root/'channels').iterdir() if (p/'complete.json').is_file())
    for old in completed[:-2]:
        for name in ('checkpoint.pt','pretrace.pt','compressed.pt','complete.pt','compression_checkpoint.pt'):
            (old/name).unlink(missing_ok=True)
