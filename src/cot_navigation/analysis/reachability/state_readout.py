"""Independent layerwise categorical/set probes, with query-held-out selection.

No navigation gradients or artifacts are retained. Set decisions use logit >= 0
(probability .5); validation loss selects each layer independently.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LayerReadout(nn.Module):
    def __init__(self, layers, dim, outputs, hidden=0):
        super().__init__()
        width = hidden or outputs
        self.w = nn.Parameter(torch.randn(layers, dim, width) / dim**.5)
        self.b = nn.Parameter(torch.zeros(layers, width))
        self.hidden = hidden
        if hidden:
            self.v = nn.Parameter(torch.randn(layers, hidden, outputs) / hidden**.5)
            self.c = nn.Parameter(torch.zeros(layers, outputs))

    def forward(self, x):
        z = torch.einsum('nld,ldk->nlk', x, self.w) + self.b
        return torch.einsum('nlk,lko->nlo', F.gelu(z), self.v) + self.c if self.hidden else z


def fit_readout(train, val, *, outputs, categorical=False, hidden=0, steps=1500, seed=0,
                row_weight=None, val_row_weight=None, batch_size=256, history_every=100,
                early_validation_steps=()):
    """Inputs x[N,L,D], y[N] or y[N,K], optional graph-node mask[N,K].

    Layer matrices stay independent. ``row_weight`` only changes the row
    average; ``None`` keeps the original unweighted loss and 256-row updates.
    Validation loss selects each layer's own step. Test data never enters.
    """
    torch.manual_seed(seed)
    device = 'cuda:0'
    mean = torch.as_tensor(train['x'].mean(0), device=device)
    scale = torch.as_tensor(train['x'].std(0).clip(.05), device=device)
    def pack(d):
        x = (torch.as_tensor(d['x'], device=device)-mean)/scale
        y = torch.as_tensor(d['y'], device=device, dtype=torch.long if categorical else torch.float32)
        mask = None if categorical else torch.as_tensor(d['mask'], device=device, dtype=torch.float32)
        return x, y, mask
    x, y, mask = pack(train); vx, vy, vm = pack(val)
    w = None if row_weight is None else torch.as_tensor(row_weight, device=device, dtype=torch.float32)
    vw = None if val_row_weight is None else torch.as_tensor(val_row_weight, device=device, dtype=torch.float32)
    if w is not None and tuple(w.shape) != (len(x),):
        raise ValueError('row_weight must have one value per training row')
    if vw is not None and tuple(vw.shape) != (len(vx),):
        raise ValueError('val_row_weight must have one value per validation row')
    net = LayerReadout(x.shape[1], x.shape[2], outputs, hidden).to(device)
    if categorical:
        if w is None:
            counts = torch.bincount(y, minlength=outputs).float().clamp_min(1)
            weight = len(y)/counts/outputs
        else:
            counts = torch.zeros(outputs, device=device).scatter_add(0, y, w).clamp_min(1)
            weight = w.sum()/counts/outputs
    else:
        if w is None:
            pos = (y*mask).sum().clamp_min(1); neg = ((1-y)*mask).sum().clamp_min(1)
        else:
            ww = w[:, None]
            pos = (y*mask*ww).sum().clamp_min(1); neg = ((1-y)*mask*ww).sum().clamp_min(1)
        weight = neg/pos
    def losses(z, target, m, rw=None):
        if categorical:
            yy = target[:, None].expand(-1, z.shape[1])
            loss = F.cross_entropy(z.flatten(0, 1), yy.flatten(), weight=weight, reduction='none')
            loss = loss.reshape(z.shape[:2])
            if rw is None:
                return loss.mean(0)
            return (loss*rw[:, None]).sum(0)/rw.sum().clamp_min(1)
        loss = F.binary_cross_entropy_with_logits(z, target[:, None].expand_as(z), pos_weight=weight, reduction='none')
        if rw is None:
            return (loss*m[:, None]).sum((0, 2))/m.sum().clamp_min(1)
        return (loss*m[:, None]*rw[:, None, None]).sum((0, 2))/(m*rw[:, None]).sum().clamp_min(1)
    def selection_score(data_x, data_y, data_m, rw):
        # Unweighted chunks match the historical selector: a per-chunk mean
        # scaled by the row count, then divided by the number of rows.
        if rw is None:
            parts = []
            width = 256 if batch_size == 256 else batch_size
            for start in range(0, len(data_x), width):
                end = min(len(data_x), start+width)
                part = losses(net(data_x[start:end]), data_y[start:end], None if data_m is None else data_m[start:end])
                parts.append(part*(end-start))
            return sum(parts)/len(data_x)
        num = torch.zeros(data_x.shape[1], device=device)
        den = torch.zeros((), device=device)
        for start in range(0, len(data_x), batch_size):
            end = min(len(data_x), start+batch_size)
            rw_i = rw[start:end]
            mm = None if data_m is None else data_m[start:end]
            z = net(data_x[start:end])
            if categorical:
                row = F.cross_entropy(z.flatten(0, 1), data_y[start:end][:, None].expand(-1, z.shape[1]).flatten(),
                                      weight=weight, reduction='none').reshape(z.shape[:2])
                num = num+(row*rw_i[:, None]).sum(0)
                den = den+rw_i.sum()
            else:
                row = F.binary_cross_entropy_with_logits(z, data_y[start:end][:, None].expand_as(z),
                                                        pos_weight=weight, reduction='none')
                num = num+(row*mm[:, None]*rw_i[:, None, None]).sum((0, 2))
                den = den+(mm*rw_i[:, None]).sum()
        return num/den.clamp_min(1)
    opt = torch.optim.AdamW(net.parameters(), lr=.001 if hidden else .005, weight_decay=.01)
    best = torch.full((x.shape[1],), float('inf'), device=device)
    state = copy.deepcopy(net.state_dict()); chosen = np.zeros(x.shape[1], int)
    rng = np.random.default_rng(seed)
    history = []
    width = 256 if row_weight is None and batch_size == 256 else batch_size
    for step in range(1, steps+1):
        ids = torch.as_tensor(rng.integers(len(x), size=min(width, len(x))), device=device)
        rw = None if w is None else w[ids]
        loss = losses(net(x[ids]), y[ids], None if categorical else mask[ids], rw).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step in early_validation_steps or step % history_every == 0 or step == steps:
            with torch.no_grad():
                score = selection_score(vx, vy, vm, vw)
                train_score = selection_score(x, y, mask, w)
                better = score < best
                best = torch.minimum(best, score)
                for key, value in net.state_dict().items():
                    state[key][better] = value[better]
                chosen[better.cpu().numpy()] = step
                history.append({'step': step, 'train_loss': train_score.detach().cpu().tolist(),
                                'val_loss': score.detach().cpu().tolist()})
    net.load_state_dict(state); net.eval().requires_grad_(False)
    return dict(net=net, mean=mean, scale=scale, steps=chosen.tolist(),
                validation_loss=best.cpu().tolist(), history=history)


@torch.no_grad()
def evaluate_readout(fitted, data, categorical=False):
    zs=[]
    for start in range(0,len(data['x']),256):
        x=torch.as_tensor(data['x'][start:start+256],device=fitted['mean'].device)
        zs.append(fitted['net']((x-fitted['mean'])/fitted['scale']).cpu().numpy())
    z=np.concatenate(zs);y=data['y'];result=[]
    for layer in range(z.shape[1]):
        if categorical:
            pred=z[:,layer].argmax(-1);classes=np.unique(y)
            item=dict(accuracy=float((pred==y).mean()),balanced_accuracy=float(np.mean([(pred[y==c]==c).mean() for c in classes])),
                      majority_accuracy=float(np.bincount(y).max()/len(y)),class_counts=np.bincount(y).tolist())
        else:
            m=data['mask'].astype(bool);yy=y.astype(bool);pred=z[:,layer]>=0
            tp=int((pred&yy&m).sum());tn=int((~pred&~yy&m).sum())
            fp=int((pred&~yy&m).sum());fn=int((~pred&yy&m).sum())
            item=dict(accuracy=(tp+tn)/max(1,tp+tn+fp+fn),balanced_accuracy=.5*(tp/max(1,tp+fn)+tn/max(1,tn+fp)),
                      f1=2*tp/max(1,2*tp+fp+fn),exact_set_accuracy=float(((pred==yy)|~m).all(-1).mean()),
                      tp=tp,tn=tn,fp=fp,fn=fn,positive_probability=float((1/(1+np.exp(-np.clip(z[:,layer],-60,60))))[yy&m].mean()) if (yy&m).any() else None,
                      negative_probability=float((1/(1+np.exp(-np.clip(z[:,layer],-60,60))))[~yy&m].mean()) if (~yy&m).any() else None)
        result.append(dict(head=layer,n=len(y),**item))
    return result
