"""Anchored thermal-response network (ATRN), a research prototype.

An encoder learns repeat-aware transient fingerprints. A support-conditioned head
predicts log diffusivity changes away from a measured anchor. Learned changes
are exactly zero at that anchor; no fixed monotonicity is imposed on materials.
"""
import torch
from torch import nn


class CurveEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(4, 16, 9, padding=4), nn.GELU(),
                                 nn.Conv1d(16, 24, 7, stride=2, padding=3), nn.GELU(),
                                 nn.Conv1d(24, width, 5, stride=2, padding=2), nn.GELU(),
                                 nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                                 nn.Linear(width*8, width), nn.LayerNorm(width))

    def forward(self, curves):
        return self.net(curves)


def temperature_features(support_T, support_logalpha, query_T):
    # Highest support temperature is the anchor. All temperatures are absolute in
    # reciprocal terms; delta uses 100 degrees as a numerical scale only.
    t0 = support_T[:, -1]
    y0 = support_logalpha[:, -1]
    dt = (query_T-t0)/100.
    if support_T.shape[1] > 1:
        slope = (y0-support_logalpha[:, 0])/((t0-support_T[:, 0])/100.).clamp_min(.05)
    else:
        slope = torch.zeros_like(y0)
    inv_delta = 300./(query_T+273.15) - 300./(t0+273.15)
    return y0, dt, slope, inv_delta


class AnchoredResponseNet(nn.Module):
    def __init__(self, aux_dim=5, width=32, curves=True):
        super().__init__()
        self.use_curves = curves
        self.encoder = CurveEncoder(width)
        self.token = nn.Sequential(nn.Linear(width+aux_dim+2, 48), nn.GELU(),
                                   nn.LayerNorm(48))
        self.head = nn.Sequential(nn.Linear(48*2+5, 48), nn.GELU(), nn.Dropout(.1),
                                  nn.Linear(48, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, curves, aux, support_T, support_logalpha, query_T):
        b, k, c, length = curves.shape
        z = self.encoder(curves.reshape(b*k, c, length)).reshape(b, k, -1)
        if not self.use_curves:
            z = torch.zeros_like(z)
        token = self.token(torch.cat([z, aux, (support_T/500.).unsqueeze(-1),
                                     (support_logalpha/5.).unsqueeze(-1)], -1))
        y0, dt, slope, inv = temperature_features(support_T, support_logalpha, query_T)
        query = torch.stack([dt, inv, slope, y0/5., support_T[:, -1]/500.], -1)
        coef = self.head(torch.cat([token.mean(1), token[:, -1], query], -1))
        # Bound extrapolation corrections without forcing a universal trend.
        delta = dt * (.8*torch.tanh(coef[:, 0]))
        delta = delta + inv*torch.tanh(coef[:, 1])
        delta = delta + dt.square()/(1+dt.abs()) * (.3*torch.tanh(coef[:, 2]))
        return y0 + delta


class CurveAutoencoder(nn.Module):
    def __init__(self, encoder, length):
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 4*length))
        self.length = length

    def forward(self, x):
        return self.decoder(self.encoder(x)).reshape(-1, 4, self.length)
