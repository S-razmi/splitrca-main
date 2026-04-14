# Acknowledgement: The code is copied and developed from
# https://github.com/hildensia/bayesian_changepoint_detection/tree/master/bayesian_changepoint_detection
# Adapted from the BARO project: https://github.com/phamquiluan/baro

from abc import ABC, abstractmethod
from functools import partial
from itertools import islice

import numpy as np
import scipy.stats as ss
from numpy.linalg import inv


class BaseLikelihood(ABC):
    """
    Abstract class template for online Bayesian changepoint detection models.
    Override pdf() and update_theta() to add new models.
    update_theta accepts **kwargs to optionally receive the timestep t.
    """

    @abstractmethod
    def pdf(self, data: np.array):
        raise NotImplementedError(
            "PDF is not defined. Please define in separate class to override this function."
        )

    @abstractmethod
    def update_theta(self, data: np.array, **kwargs):
        raise NotImplementedError(
            "Update theta is not defined. Please define in separate class to override this function."
        )


class MultivariateT(BaseLikelihood):
    def __init__(
        self,
        dims: int = 1,
        dof: int = 0,
        kappa: int = 1,
        mu: float = -1,
        scale: float = -1,
    ):
        """
        Multivariate student T distribution as the posterior predictive.
        Implies a multivariate Gaussian on the data, a Wishart prior on the
        precision, and a Gaussian prior on the mean.
        Implementation based on Haines, T.S., Gaussian Conjugate Prior Cheat Sheet.

        Parameters:
            dims  -- number of variables
            dof   -- degrees of freedom on the prior precision (default: dims+1)
            kappa -- number of prior observations (default: 1)
            mu    -- mean of the prior on the mean (default: 0 vector)
            scale -- mean of the prior on the precision (default: identity)
        """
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
        """
        Returns the probability of the observed data under current and historical parameters.
        Parameters:
            data -- datapoints to evaluate (shape: 1 x D)
        """
        self.t += 1
        t_dof = self.dof - self.dims + 1
        expanded = np.expand_dims((self.kappa * t_dof) / (self.kappa + 1), (1, 2))
        ret = np.empty(self.t)
        try:
            for i, (df, loc, shape) in islice(
                enumerate(zip(t_dof, self.mu, inv(expanded * self.scale))), self.t
            ):
                ret[i] = ss.multivariate_t.pdf(x=data, df=df, loc=loc, shape=shape)
        except AttributeError:
            raise Exception(
                "You need scipy 1.6.0 or greater to use the multivariate t distribution"
            )
        return ret

    def update_theta(self, data: np.array, **kwargs):
        """
        Bayesian update on the prior parameters given new data.
        Parameters:
            data -- datapoints to evaluate (shape: 1 x D)
        """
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
    """
    Hazard function for Bayesian online learning.
    Parameters:
        lam -- expected run length (controls how often changepoints occur)
        r   -- R matrix
    """
    return 1 / lam * np.ones(r.shape)


hazard_function = partial(constant_hazard, 250)


def online_changepoint_detection(data, hazard_function, log_likelihood_class):
    """
    Bayesian Online Changepoint Detection (Adams & MacKay, 2007).

    Parameters:
        data                -- time series array (T x D)
        hazard_function     -- prior over run lengths
        log_likelihood_class -- likelihood model (e.g. MultivariateT)

    Returns:
        R     -- probability matrix: R[r, t] = P(run length == r at time t)
        maxes -- argmax of each column of R (most probable run length per timestep)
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
