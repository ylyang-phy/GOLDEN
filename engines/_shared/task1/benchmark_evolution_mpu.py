"""Selected numerical helpers from the recorded production source."""
import torch

def save(path,state,**metadata):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(cores=[a.cpu() for a in state],**metadata),tmp);tmp.replace(path)

def load(path,device):
    data=torch.load(path,map_location=device,weights_only=False)
    return data['cores'],data
