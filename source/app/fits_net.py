"""FITS v3 신경망. 학습(Colab)과 실게임 추론이 같은 파일을 쓴다."""
import numpy as np
import torch
import torch.nn as nn
from fits_sim import (F_CTX, F_MAP, F_EN, F_CARD, F_TILE, MAX_E, HAND, NT, N_ACT, OBS_DIM, SPEC_VERSION,
                      F_CTX0, F_EN0, F_CARD0, F_TILE0, F_CTX1, F_EN1, F_TILE1, F_CTX2, F_EN2, F_TILE2)


def mlp(*sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class FitsNet(nn.Module):
    """카드 h를 칸 k에 쓰는 행동의 점수 = q_h · k_k / sqrt(d) + b_h. 카드와 칸을 따로 인코딩해 가볍다."""

    def __init__(self, d=64, w=256):
        super().__init__()
        self.cfg = dict(d=d, w=w)
        self.d = d
        self.enemy, self.card, self.tile = mlp(F_EN, d, d), mlp(F_CARD, d, d), mlp(F_TILE, d, d)
        self.body = mlp(F_CTX + F_MAP + 4 * d, w, w)
        self.to_card, self.to_tile = nn.Linear(w, d), nn.Linear(w, d)
        self.q, self.k = nn.Sequential(mlp(d, d), nn.Linear(d, d)), nn.Sequential(mlp(d, d), nn.Linear(d, d))
        self.b = nn.Linear(d, 1)
        self.end = nn.Linear(w, 1)
        self.value = nn.Sequential(mlp(w, 128), nn.Linear(128, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2 ** 0.5); nn.init.zeros_(m.bias)
        for m in (self.q[-1], self.k[-1], self.b, self.end):
            nn.init.orthogonal_(m.weight, 0.1)
        nn.init.orthogonal_(self.value[-1].weight, 1.0)

    def forward(self, obs, mask):
        n = obs.shape[0]
        flat, en, ca, ti = torch.split(obs, [F_CTX + F_MAP, MAX_E * F_EN, HAND * F_CARD, NT * F_TILE], 1)
        en = self.enemy(en.reshape(n, MAX_E, F_EN))
        ca = self.card(ca.reshape(n, HAND, F_CARD))
        ti = self.tile(ti.reshape(n, NT, F_TILE))
        x = self.body(torch.cat([flat, en.amax(1), en.mean(1), ca.amax(1), ti.amax(1)], 1))
        ca = torch.relu(ca + self.to_card(x)[:, None])
        ti = torch.relu(ti + self.to_tile(x)[:, None])
        s = torch.bmm(self.q(ca), self.k(ti).transpose(1, 2)) / self.d ** 0.5 + self.b(ca)
        logits = torch.cat([s.reshape(n, -1), self.end(x)], 1)
        return logits.masked_fill(~mask, -1e9), self.value(x).squeeze(1)


def save_net(path, net, **extra):
    torch.save({"spec": SPEC_VERSION, "obs_dim": OBS_DIM, "n_act": N_ACT, "cfg": net.cfg, "net": net.state_dict(), **extra}, path)


def upgrade(ck):
    """규격 3.0~3.2 모델을 지금 규격으로 바꾼다. 늘어난 입력 칸의 가중치를 0으로 넣으므로 옛 정보로는 똑같이 판단한다."""
    net = dict(ck["net"])
    c, e, k, t = {"3.0": (F_CTX0, F_EN0, F_CARD0, F_TILE0), "3.1": (F_CTX1, F_EN1, F_CARD, F_TILE1), "3.2": (F_CTX2, F_EN2, F_CARD, F_TILE2)}[ck["spec"]]
    for key, at, new in (("enemy.0.weight", e, F_EN), ("card.0.weight", k, F_CARD), ("tile.0.weight", t, F_TILE), ("body.0.weight", c, F_CTX)):
        w = net[key]
        net[key] = torch.cat([w[:, :at], w.new_zeros(w.shape[0], new - at), w[:, at:]], 1)
    out = {k: v for k, v in ck.items() if k != "opt"}           # 최적화 상태는 크기가 달라 버린다
    out.update(net=net, spec=SPEC_VERSION, obs_dim=OBS_DIM, n_act=N_ACT)
    print(f"규격 {ck['spec']} 모델을 {SPEC_VERSION}로 바꿔 읽었습니다.")
    return out


def load_net(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["spec"] in ("3.0", "3.1", "3.2"):
        ck = upgrade(ck)
    if ck["spec"] != SPEC_VERSION or ck["obs_dim"] != OBS_DIM:
        raise ValueError(f"모델 규격 {ck['spec']}/{ck['obs_dim']}이 코드 규격 {SPEC_VERSION}/{OBS_DIM}과 다릅니다.")
    net = FitsNet(**ck["cfg"]).to(device)
    net.load_state_dict(ck["net"])
    return net, ck


@torch.no_grad()
def act(net, obs, mask, greedy=True):
    dev = next(net.parameters()).device
    o = torch.as_tensor(np.atleast_2d(obs)).to(dev); m = torch.as_tensor(np.atleast_2d(mask)).to(dev)
    logits, _ = net(o, m)
    if greedy:
        return logits.argmax(1).cpu().numpy()
    return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
