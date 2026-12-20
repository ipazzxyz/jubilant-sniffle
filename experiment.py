import hashlib, json, platform, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

T, D, B, STEPS = 32, 32, 8, 1000
torch.set_num_threads(1)
raw = Path('input.txt').read_bytes()
assert hashlib.sha256(raw).hexdigest() == '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
vocab = sorted(set(raw))
data = torch.tensor([vocab.index(c) for c in raw])
cut = len(data)*9//10
train, valid = data[:cut], data[cut:]

def windows(source, starts):
    seq = source[starts[..., None] + torch.arange(T+1)]
    return seq[..., :-1], seq[..., 1:]

vx, vy = windows(valid, torch.linspace(0,len(valid)-T-1,256).long())

class LM(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.token = nn.Embedding(len(vocab), D)
        self.pos = nn.Embedding(T, D)
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in range(3))
        self.att = nn.MultiheadAttention(D, 4, batch_first=True)
        self.register_buffer('mask', torch.ones(T,T,dtype=torch.bool).triu(1))
        self.head = nn.Linear(D, len(vocab))
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(D,64), nn.GELU(),
                                                  nn.Linear(64,D)) for _ in range(n))
        self.router = nn.Linear(D,n)

    def forward(self, ids):
        x = self.token(ids) + self.pos(torch.arange(ids.size(1)))
        h = self.norms[0](x)
        x = x + self.att(h,h,h,attn_mask=self.mask[:ids.size(1),:ids.size(1)],
                         need_weights=False)[0]
        h = self.norms[1](x).flatten(0,1)
        p = self.router(h).softmax(-1)
        weight, route = p.max(-1)
        out = torch.zeros_like(h)
        for j, expert in enumerate(self.experts):
            idx = (route == j).nonzero().flatten()
            if idx.numel():
                out[idx] = expert(h[idx]) * weight[idx,None]
        freq = torch.bincount(route, minlength=p.size(1)) / len(route)
        aux = p.size(1) * (freq*p.mean(0)).sum()
        return self.head(self.norms[2](x+out.view_as(x))), aux, freq

def loss(logits, targets):
    return F.cross_entropy(logits.flatten(0,1), targets.flatten())

def run(n, seed):
    torch.manual_seed(seed)
    model = LM(n)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    starts = torch.randint(len(train)-T,(STEPS,B),generator=torch.Generator().manual_seed(seed))
    inputs, targets = windows(train, starts)
    curve, seconds = [], 0
    for step in range(STEPS+1):
        if step % 100 == 0:
            with torch.no_grad():
                logits, _, freq = model(vx)
                curve.append(loss(logits,vy).item())
        if step == STEPS:
            break
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits, aux, _ = model(inputs[step])
        (loss(logits,targets[step])+.1*aux).backward()
        opt.step()
        seconds += time.perf_counter()-start
    total = sum(p.numel() for p in model.parameters())
    active = total-(n-1)*sum(p.numel() for p in model.experts[0].parameters())
    print(n,seed,curve[-1],seconds,flush=True)
    return dict(n=n,seed=seed,curve=curve,seconds=seconds,total=total,active=active,shares=freq.tolist())

if __name__ == '__main__':
    results = dict(torch=torch.__version__,platform=platform.platform(),runs=[])
    for seed, order in zip([11,23,37],[(2,4,8),(4,8,2),(8,2,4)]):
        for n in order:
            results['runs'].append(run(n,seed))
    Path('results.json').write_text(json.dumps(results,indent=2))
