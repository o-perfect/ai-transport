"""Stage 2: a small Gaussian HMM with diagonal covariance, in plain numpy.

Diagonal covariance keeps each week's state explainable as a sum of one
evidence term per feature plus a memory term (see `explain`).
"""

import numpy as np

# Ordered from mildest to worst. What each state means in traffic is set by the
# caller (strait_risk.api.STATE_SHARE), not learned: learned states took their
# meaning from whichever episodes happened to be in the data.
STATES = ["Normal", "Reduced", "Closed"]


class DiagGaussianHMM:
    def __init__(self, n_states=3, sticky=20.0, n_iter=300, tol=1e-6, var_floor=1e-3,
                 tied=(), trans_floor=0.0, fixed_means=None):
        """tied: feature indices whose variance is shared by all states. With the
        traffic level tied, the boundaries between states are plain cut-offs on
        the level, so lower traffic can never give a milder state.
        trans_floor: least weekly probability of every state change, so changes
        never seen in the data (Reduced -> Closed) are not ruled out.
        fixed_means: (K, F) array; non-NaN entries are kept as given instead of
        being fitted, so a state can be defined in advance ("Closed = a tenth of
        normal traffic") rather than learned from whichever episodes exist."""
        self.K, self.sticky, self.n_iter, self.tol, self.var_floor = n_states, sticky, n_iter, tol, var_floor
        self.tied, self.trans_floor = list(tied), trans_floor
        self.fixed_means = None if fixed_means is None else np.asarray(fixed_means, float)

    # --- pieces -----------------------------------------------------------------
    def log_emission_parts(self, X):
        """(T, K, F): log N(x_tf | mu_kf, var_kf), one term per feature."""
        d = X[:, None, :] - self.means[None]
        return -0.5 * (d ** 2 / self.vars[None] + np.log(2 * np.pi * self.vars[None]))

    def _forward_backward(self, X):
        logB = self.log_emission_parts(X).sum(-1)
        off = logB.max(1, keepdims=True)
        B = np.exp(logB - off)
        T, K = B.shape
        alpha, beta, s = np.zeros((T, K)), np.ones((T, K)), np.zeros(T)
        alpha[0] = self.start * B[0]
        s[0] = alpha[0].sum()
        alpha[0] /= s[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * B[t]
            s[t] = alpha[t].sum()
            alpha[t] /= s[t]
        for t in range(T - 2, -1, -1):
            beta[t] = self.A @ (B[t + 1] * beta[t + 1]) / s[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        xi = np.zeros((K, K))
        for t in range(T - 1):
            xi += alpha[t][:, None] * self.A * (B[t + 1] * beta[t + 1])[None] / s[t + 1]
        return gamma, xi, np.log(s).sum() + off.sum()

    # --- fitting ----------------------------------------------------------------
    def fit(self, seqs, init_labels):
        """EM over several independent sequences (one per strait), seeded from
        Stage 1 labels so the states start out meaning Normal/Stressed/Disrupted."""
        X, L = np.vstack(seqs), np.concatenate(init_labels)
        self.means = self._fix(np.array([X[L == k].mean(0) for k in range(self.K)]))
        self.vars = self._tie(np.array([X[L == k].var(0) for k in range(self.K)]),
                              np.array([(L == k).sum() for k in range(self.K)])) + self.var_floor
        self.start = np.full(self.K, 1 / self.K)
        prior = 1 + self.sticky * np.eye(self.K)  # Dirichlet pseudo-counts favouring persistence
        counts = prior.copy()
        for l in init_labels:
            np.add.at(counts, (l[:-1], l[1:]), 1)
        self.A = self._floor(counts / counts.sum(1, keepdims=True))
        last = -np.inf
        for it in range(self.n_iter):
            g_all, xi_all, start, ll = [], np.zeros((self.K, self.K)), np.ones(self.K), 0
            for x in seqs:
                g, xi, l = self._forward_backward(x)
                g_all.append(g)
                xi_all += xi
                start += g[0]
                ll += l
            G = np.vstack(g_all)
            w = G.sum(0)
            self.means = self._fix((G.T @ X) / w[:, None])
            self.vars = self._tie(np.array([(G[:, k:k + 1] * (X - self.means[k]) ** 2).sum(0) / w[k]
                                            for k in range(self.K)]), w) + self.var_floor
            self.A = (xi_all + prior - 1 + 1e-9)
            self.A = self._floor(self.A / self.A.sum(1, keepdims=True))
            self.start = start / start.sum()
            if ll - last < self.tol:
                break
            last = ll
        self.loglik, self.iterations = ll, it + 1
        # Name states by traffic level (feature 0): highest = Normal, lowest = Closed.
        order = np.argsort(-self.means[:, 0])
        self.means, self.vars = self.means[order], self.vars[order]
        self.A, self.start = self.A[np.ix_(order, order)], self.start[order]
        return self

    def _fix(self, m):
        if self.fixed_means is None:
            return m
        return np.where(np.isnan(self.fixed_means), m, self.fixed_means)

    def _tie(self, v, w):
        """Replace the tied features' per-state variances by their pooled value."""
        if self.tied:
            v = v.copy()
            v[:, self.tied] = (w[:, None] * v[:, self.tied]).sum(0) / w.sum()
        return v

    def _floor(self, A):
        """Raise every off-diagonal probability to at least trans_floor."""
        if self.trans_floor <= 0:
            return A
        off = ~np.eye(self.K, dtype=bool)
        A = np.where(off, np.maximum(A, self.trans_floor), A)
        return A / A.sum(1, keepdims=True)

    def n_params(self):
        F = self.means.shape[1]
        return self.K * 2 * F + self.K * (self.K - 1) + (self.K - 1)

    # --- inference --------------------------------------------------------------
    def filter(self, X):
        """Filtered P(state_t | x_1..x_t) (no look-ahead) and the one-step prior
        P(state_t | x_1..x_{t-1}) carried over from last week."""
        logB = self.log_emission_parts(X).sum(-1)
        B = np.exp(logB - logB.max(1, keepdims=True))
        T = len(X)
        post, prior = np.zeros((T, self.K)), np.zeros((T, self.K))
        p = self.start
        for t in range(T):
            prior[t] = p
            a = p * B[t]
            post[t] = a / a.sum()
            p = post[t] @ self.A
        return post, prior

    def cutoffs(self):
        """Values of feature 0 where the emission alone switches between adjacent
        states (the memory term then shifts them for a strait already in a state).
        Midpoints, exact when feature 0's variance is tied across states."""
        assert 0 in self.tied, "cut-offs are only plain midpoints with a tied variance"
        return (self.means[:-1, 0] + self.means[1:, 0]) / 2

    def explain(self, x, prior, a="Closed", b="Normal"):
        """Log-odds of state a vs b this week = memory term + one term per feature.
        Exact for diagonal covariance."""
        i, j = STATES.index(a), STATES.index(b)
        parts = self.log_emission_parts(x[None])[0]
        memory = np.log(prior[i] + 1e-300) - np.log(prior[j] + 1e-300)
        return memory, parts[i] - parts[j]

    def durations(self):
        return 1 / (1 - np.diag(self.A))
