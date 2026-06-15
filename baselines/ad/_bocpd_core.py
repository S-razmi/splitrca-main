# Copied from https://github.com/phamquiluan/baro/blob/main/baro/_bocpd.py
# which itself is adapted from:
# https://github.com/hildensia/bayesian_changepoint_detection

from abc import ABC, abstractmethod
from functools import partial
from itertools import islice

import numpy as np
import scipy.stats as ss
from numpy.linalg import inv


class BaseLikelihood(ABC):
    @abstractmethod
    def pdf(self, data: np.array):
        raise NotImplementedError

    @abstractmethod
    def update_theta(self, data: np.array, **kwargs):
        raise NotImplementedError


class MultivariateT(BaseLikelihood):
    def __init__(
        self,
        dims: int = 1,
        # dof: degrees of freedom on the prior precision; default = dims + 1
        dof: int = 0,
        # kappa: number of prior pseudo-observations for the mean
        kappa: int = 1,
        # mu: prior mean (scalar, broadcast to vector); -1 → zero vector
        mu: float = -1,
        # scale: prior mean of precision matrix; -1 → identity
        scale: float = -1,
    ):
        if dof == 0:
            dof = dims + 1
        if mu == -1:
            mu = [0] * dims
        else:
            mu = [mu] * dims
        if scale == -1:
            scale = np.identity(dims)
        else:
            scale = np.identity(scale)

        self.t = 0
        self.dims = dims
        self.dof = np.array([dof])
        self.kappa = np.array([kappa])
        self.mu = np.array([mu])
        self.scale = np.array([scale])

    def pdf(self, data: np.array):
        self.t += 1
        t_dof = self.dof - self.dims + 1
        expanded = np.expand_dims((self.kappa * t_dof) / (self.kappa + 1), (1, 2))
        ret = np.empty(self.t)
        for i, (df, loc, shape) in islice(
            enumerate(zip(t_dof, self.mu, inv(expanded * self.scale))), self.t
        ):
            ret[i] = ss.multivariate_t.pdf(x=data, df=df, loc=loc, shape=shape)
        return ret

    def update_theta(self, data: np.array, **kwargs):
        centered = data - self.mu
        self.scale = np.concatenate(
            [
                self.scale[:1],
                inv(
                    inv(self.scale)
                    + np.expand_dims(self.kappa / (self.kappa + 1), (1, 2))
                    * (np.expand_dims(centered, 2) @ np.expand_dims(centered, 1))
                ),
            ]
        )
        self.mu = np.concatenate(
            [
                self.mu[:1],
                (np.expand_dims(self.kappa, 1) * self.mu + data)
                / np.expand_dims(self.kappa + 1, 1),
            ]
        )
        self.dof = np.concatenate([self.dof[:1], self.dof + 1])
        self.kappa = np.concatenate([self.kappa[:1], self.kappa + 1])


def constant_hazard(lam, r):
    # lam: expected run length between changepoints
    return 1 / lam * np.ones(r.shape)


def online_changepoint_detection(data, hazard_function, log_likelihood_class):
    """
    Adams & MacKay 2007 — Online Bayesian Changepoint Detection.

    Returns:
        R     -- run-length probability matrix  R[r, t] = P(run_length == r at time t)
        maxes -- argmax of R over r for each t (most probable run length per timestep)
    """
    maxes = np.zeros(len(data) + 1)
    R = np.zeros((len(data) + 1, len(data) + 1))
    R[0, 0] = 1

    for t, x in enumerate(data):
        predprobs = log_likelihood_class.pdf(x)
        H = hazard_function(np.array(range(t + 1)))

        R[1 : t + 2, t + 1] = R[0 : t + 1, t] * predprobs * (1 - H)
        R[0, t + 1] = np.sum(R[0 : t + 1, t] * predprobs * H)
        R[:, t + 1] = R[:, t + 1] / np.sum(R[:, t + 1])

        log_likelihood_class.update_theta(x, t=t)
        maxes[t] = R[:, t].argmax()

    return R, maxes
