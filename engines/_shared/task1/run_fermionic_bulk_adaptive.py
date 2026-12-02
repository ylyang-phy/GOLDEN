"""Selected numerical helpers from the recorded production source."""
import os

def link_checkpoint(source,destination):
    """Atomically give an immutable saved result another name, without a copy."""
    if destination.exists() and os.path.samefile(source,destination):return
    temporary=destination.with_name(destination.name+'.linktmp')
    if temporary.exists():temporary.unlink()
    os.link(source,temporary)
    temporary.replace(destination)
