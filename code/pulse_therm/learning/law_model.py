"""Response-conditioned, anchored mixtures of temperature response laws.

Law weights are predictive coordinates, not measured scattering contributions.
All transforms fit on the supplied training partition only. No target waveform
is accepted by the estimator. The finite dictionary regularizes extrapolation.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from torch import nn

LAW_NAMES = ['constant_anchor', 'power', 'reciprocal_T', 'log_linear',
             'saturating', 'inverse_alpha_linear', 'alpha_linear']
PRIOR = np.asarray([.1,.3,.25,.05,.2,.05,.05],dtype='float32')


def validate_law_inputs(a):
    t = np.asarray(a['support_T'], dtype='float64')
    y = np.asarray(a['support_logalpha'], dtype='float64')
    q = np.asarray(a['query_T'], dtype='float64')
    if t.ndim != 2 or t.shape[1] != 2 or y.shape != t.shape or q.shape != (len(t),):
        raise ValueError('Expected support_T/logalpha [N,2] and query_T [N]')
    if not len(t) or not all(np.isfinite(v).all() for v in (t, y, q)):
        raise ValueError('Nonempty finite support and query arrays required')
    if np.any(t <= -273.15) or np.any(q <= -273.15):
        raise ValueError('Temperatures must exceed absolute zero')
    if np.any(t[:,1]-t[:,0] < 5.) or np.any(q < t[:,1]):
        raise ValueError('Support gap must be >=5 C; query must be at/above the anchor')
    return t, y, q


def law_changes(a):
    """Candidates in log alpha relative to highest observed support temperature."""
    t, y, q = validate_law_inputs(a)
    t, q = t+273.15, q+273.15
    gap = t[:,1]-t[:,0]
    if np.any(gap<4.99) or np.any(q<t[:,1]-1e-4):
        raise ValueError('Requires separated supports and nonnegative extrapolation horizon')
    dy, delta = y[:,1]-y[:,0], q-t[:,1]
    power = dy*np.log(q/t[:,1])/np.log(t[:,1]/t[:,0])
    reciprocal = dy*(1/q-1/t[:,1])/(1/t[:,1]-1/t[:,0])
    linear_log = dy*delta/gap
    tau = 150.
    sat = dy*np.exp(-gap/tau)*np.expm1(-delta/tau)/np.expm1(-gap/tau)
    alpha = np.exp(y)
    inv_ratio = 1+(1/alpha[:,1]-1/alpha[:,0])/gap*delta*alpha[:,1]
    inverse_linear = -np.log(np.maximum(inv_ratio,.1))
    alpha_ratio = 1+(alpha[:,1]-alpha[:,0])/gap*delta/alpha[:,1]
    linear_alpha = np.log(np.maximum(alpha_ratio,.1))
    return np.clip(np.column_stack([np.zeros_like(q),power,reciprocal,linear_log,
                                    sat,inverse_linear,linear_alpha]),-np.log(10),np.log(10)).astype('float32')


class FingerprintTransform:
    """Low-dimensional waveform description fit on training cells only."""
    def __init__(self, use_waveforms=True):
        self.use_waveforms = use_waveforms

    def raw(self, a):
        validate_law_inputs(a)
        t = np.asarray(a['support_T'],dtype='float64')+273.15
        q = np.asarray(a['query_T'],dtype='float64')+273.15
        y = np.asarray(a['support_logalpha'],dtype='float64')
        gap = t[:,1]-t[:,0]
        dy = y[:,1]-y[:,0]
        exponent = dy/np.log(t[:,1]/t[:,0])
        values = [y, t/500., np.asarray(a['aux']).reshape(len(q),-1),
                  np.column_stack([q/500.,(q-t[:,1])/300.,dy,np.clip(exponent,-6,6),
                                   (q-t[:,1])/gap])]
        if self.use_waveforms:
            b,k,c,length = a['curves'].shape
            z = self.pca.transform(a['curves'].reshape(b*k,c*length)).reshape(b,k,-1)
            values += [z[:,0], z[:,1]-z[:,0]]
        return np.column_stack(values).astype('float32')

    def fit(self, a, train_cell_curves):
        if self.use_waveforms:
            n = min(8,len(train_cell_curves)-1)
            self.pca = PCA(n_components=n,svd_solver='randomized',random_state=1701)
            self.pca.fit(train_cell_curves.reshape(len(train_cell_curves),-1))
        self.scaler = StandardScaler().fit(self.raw(a))
        return self

    def transform(self, a):
        return np.clip(self.scaler.transform(self.raw(a)),-6,6).astype('float32')


def measurement_weights(mids):
    names, count = np.unique(mids,return_counts=True)
    counts = dict(zip(names,count))
    w = np.asarray([1./counts[mid] for mid in mids],dtype='float32')
    return w/w.mean()


class LawGate:
    def __init__(self, use_waveforms=True, epochs=220, seed=17):
        self.use_waveforms, self.epochs, self.seed = use_waveforms, epochs, seed

    def fit(self, a, train_cell_curves):
        torch.manual_seed(self.seed)
        self.transformer = FingerprintTransform(self.use_waveforms).fit(a,train_cell_curves)
        x = torch.from_numpy(self.transformer.transform(a))
        laws = torch.from_numpy(law_changes(a))
        target = torch.tensor(a['target']-a['support_logalpha'][:,-1],dtype=torch.float32)
        weight = torch.from_numpy(measurement_weights(a['mids']))
        # Small gate, strong decay and shrinkage toward a fixed scientific prior.
        self.net = nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh(),
                                 nn.Linear(12,len(LAW_NAMES)))
        nn.init.zeros_(self.net[-1].weight)
        self.net[-1].bias.data.copy_(torch.log(torch.tensor(PRIOR)))
        optimizer = torch.optim.AdamW(self.net.parameters(),lr=.008,weight_decay=.04)
        prior = torch.tensor(PRIOR)
        self.net.train()
        for _ in range(self.epochs):
            gates = self.net(x).softmax(-1)
            prediction = (gates*laws).sum(-1)
            loss = (nn.functional.huber_loss(prediction,target,reduction='none',delta=.15)*weight).mean()
            loss += .003*(gates*(gates.clamp_min(1e-8).log()-prior.log())).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.net.eval()
        return self

    def gates(self, a):
        with torch.no_grad():
            x = torch.from_numpy(self.transformer.transform(a))
            return self.net(x).softmax(-1).numpy()

    def predict(self, a):
        return a['support_logalpha'][:,-1]+np.sum(self.gates(a)*law_changes(a),axis=-1)


class ResponseForest:
    def __init__(self, leaf=8, use_waveforms=False, seed=17):
        self.leaf, self.use_waveforms, self.seed = leaf,use_waveforms,seed

    def fit(self, a, train_cell_curves):
        self.transformer = FingerprintTransform(self.use_waveforms).fit(a,train_cell_curves)
        x = self.transformer.transform(a)
        self.regressor = ExtraTreesRegressor(n_estimators=240,min_samples_leaf=self.leaf,
                                            max_features=.8,random_state=self.seed,n_jobs=4)
        self.regressor.fit(x,a['target']-a['support_logalpha'][:,-1],
                           sample_weight=measurement_weights(a['mids']))
        return self

    def predict(self, a):
        delta = self.regressor.predict(self.transformer.transform(a))
        # Same finite response envelope as the law dictionary.
        return a['support_logalpha'][:,-1]+np.clip(delta,-np.log(10),np.log(10))


class FixedLaw:
    def __init__(self, law='prior'):
        self.law = law

    def fit(self, a, train_cell_curves):
        return self

    def predict(self, a):
        laws = law_changes(a)
        delta = laws@PRIOR if self.law=='prior' else laws[:,LAW_NAMES.index(self.law)]
        return a['support_logalpha'][:,-1]+delta


class PriorResidualForest:
    """Learn bounded departures from anchored response laws, not the full change.

    Fixed shrinkage and a bounded correction protect extrapolation in sparsely
    represented material regimes. The fitted forest never receives identities.
    """
    def __init__(self, shrink=.5, use_waveforms=True, seed=17):
        self.shrink,self.use_waveforms,self.seed=shrink,use_waveforms,seed

    def fit(self,a,train_cell_curves):
        self.transformer=FingerprintTransform(self.use_waveforms).fit(a,train_cell_curves)
        self.regressor=ExtraTreesRegressor(n_estimators=240,min_samples_leaf=8,
            max_features=.8,random_state=self.seed,n_jobs=4)
        baseline=FixedLaw('prior').predict(a)
        self.regressor.fit(self.transformer.transform(a),a['target']-baseline,
                           sample_weight=measurement_weights(a['mids']))
        return self

    def predict(self,a):
        correction=self.regressor.predict(self.transformer.transform(a))
        correction=self.shrink*np.clip(correction,-np.log(1.5),np.log(1.5))
        # Exact agreement at the measured anchor. The 0..5 C transition is an
        # inference boundary convention; all evaluated queries are >=5 C away.
        horizon=np.asarray(a['query_T'])-np.asarray(a['support_T'])[:,-1]
        correction*=np.clip(horizon/5.,0.,1.)
        return FixedLaw('prior').predict(a)+correction


def balanced_weights(a):
    """Equal groups, equal measurements within group, equal queries within series."""
    if 'groups' not in a:
        return measurement_weights(a['mids'])
    groups, mids = np.asarray(a['groups']), np.asarray(a['mids'])
    weights = np.zeros(len(mids), dtype='float64')
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        for mid in np.unique(mids[ids]):
            ix = ids[mids[ids] == mid]
            weights[ix] = 1. / (len(np.unique(mids[ids])) * len(ix))
    return weights / weights.mean()


class LearnedLawMixture:
    """Seven global nonnegative response-law weights, learned only on train labels.

    These empirical predictive weights are not microscopic channel fractions.
    The regularizer shrinks toward the historical fixed dictionary mixture.
    """
    def __init__(self, regularization=.1):
        self.regularization = regularization

    def fit(self, a, train_cell_curves=None):
        x = law_changes(a).astype('float64')
        y = np.asarray(a['target']) - a['support_logalpha'][:,-1]
        w = balanced_weights(a); w /= w.sum()
        prior = PRIOR.astype('float64'); prior /= prior.sum()
        def objective(coef):
            error = x @ coef - y
            value = np.sum(w * error**2) + self.regularization * np.sum((coef-prior)**2)
            gradient = 2 * x.T @ (w*error) + 2*self.regularization*(coef-prior)
            return value, gradient
        result = minimize(objective, prior, jac=True, method='SLSQP',
            bounds=[(0.,1.)]*len(prior),
            constraints={'type':'eq','fun':lambda v:v.sum()-1.,'jac':lambda v:np.ones_like(v)},
            options={'ftol':1e-12,'maxiter':300})
        if not result.success:
            raise RuntimeError(f'Law-mixture optimization failed: {result.message}')
        self.coef_ = np.maximum(result.x,0); self.coef_ /= self.coef_.sum()
        return self

    def predict(self, a):
        return a['support_logalpha'][:,-1] + law_changes(a) @ self.coef_


class HorizonResidualForest:
    """Learn response-rate corrections from support state, with continuous horizon.

    Query T is excluded from forest features: its only effect is the smooth
    temperature span factor and anchored empirical baseline. Bounds are modeling
    assumptions, not experimentally established universal limits.
    """
    def __init__(self, shrink=.25, seed=17):
        self.shrink, self.seed = shrink, seed

    @staticmethod
    def span(a):
        t, _, q = validate_law_inputs(a)
        anchor = t[:,1]+273.15
        return np.log1p((q-t[:,1])/anchor) / np.log1p(100./anchor)

    @staticmethod
    def support_features(a):
        # Fixed 100 C feature query removes actual prediction horizon from trees.
        return {**a, 'query_T':np.asarray(a['support_T'])[:,-1]+100.}

    def fit(self, a, train_cell_curves=None):
        span = self.span(a)
        if np.any(span <= 0):
            raise ValueError('Training queries must be above the support anchor')
        support = self.support_features(a)
        self.transformer = FingerprintTransform(False).fit(support,train_cell_curves)
        target = (a['target']-FixedLaw('prior').predict(a))/span
        self.regressor = ExtraTreesRegressor(n_estimators=240,min_samples_leaf=8,
            max_features=.8,random_state=self.seed,n_jobs=4)
        self.regressor.fit(self.transformer.transform(support),np.clip(target,-1.,1.),
            sample_weight=balanced_weights(a)*np.minimum(span,1.)**2)
        return self

    def predict(self, a):
        rate = self.regressor.predict(self.transformer.transform(self.support_features(a)))
        limit = np.log(1.5)
        correction = self.shrink*limit*np.tanh(self.span(a)*rate/limit)
        return FixedLaw('prior').predict(a)+correction


def candidate_specs(protocol='v1'):
    # Frozen grid: keep small to limit model-selection overfitting.
    if protocol=='v4':
        return candidate_specs('v3') + ['mixture_010','mixture_100','horizon_025','horizon_050']
    if protocol=='v3':
        return [f'residual_{source}_{shrink}' for source in ['wave','scalar']
                for shrink in ['025','050']]+['prior','power','reciprocal_T','constant_anchor']
    base=['gate_wave','gate_scalar','forest_wave_8','forest_scalar_8',
          'forest_scalar_16','prior','power','reciprocal_T','constant_anchor']
    if protocol=='v2':
        base += [f'residual_{source}_{shrink}' for source in ['wave','scalar']
                 for shrink in ['025','050','100']]
    return base


def build_model(spec, seed=17, gate_epochs=220):
    if spec.startswith('mixture_'):
        return LearnedLawMixture(regularization=int(spec.rsplit('_',1)[1])/100)
    if spec.startswith('horizon_'):
        return HorizonResidualForest(shrink=int(spec.rsplit('_',1)[1])/100,seed=seed)
    if spec.startswith('residual_'):
        return PriorResidualForest(shrink=int(spec.rsplit('_',1)[1])/100,
                                   use_waveforms='_wave_' in spec,seed=seed)
    if spec.startswith('gate_'):
        return LawGate(use_waveforms=spec=='gate_wave',epochs=gate_epochs,seed=seed)
    if spec.startswith('forest_'):
        return ResponseForest(leaf=int(spec.rsplit('_',1)[1]),use_waveforms='wave' in spec,seed=seed)
    if spec in ['prior','power','reciprocal_T','constant_anchor']:
        return FixedLaw(spec)
    raise ValueError(spec)
