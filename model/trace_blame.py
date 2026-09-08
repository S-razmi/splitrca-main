"""Distributed trace-blame root-cause ranking.

Reading guide: start at rank_by_trace_blame() at the bottom of this file.
Think of blame as points: more final points means a stronger root-cause candidate.
For A -> B (A calls B), the steps are:
  1. Average each node's anomaly scores into time buckets.
  2. Learn each call edge's normal latency from early pre-fault buckets.
  3. Check which calls are unusually slow in the bucket being investigated.
  4. Reduce slowness shared across outgoing calls: the caller may be overloaded.
  5. Check the callee's own anomaly score before assigning it blame.
  6. Choose what fraction of points the caller keeps and sends downstream.
  7. Pass points for several rounds, starting fresh in each time bucket.
  8. Average the final points across buckets and rank nodes highest first.

Each node holds only its own data: the anomaly score its own model produces
(`z_raw` for that node) and the latency of the calls it itself made (its client
spans and its datastore driver spans).  Blame flows along call edges in K
synchronous rounds; a node sends a scalar to each callee and receives a scalar
from each caller, nothing else.

A node whose outgoing calls are all normal keeps its blame -- that is what a root
cause looks like locally.  A node that is slow only because a callee is slow
hands its blame downstream.

Per bucket m, node i computes from its own data
    z_i(m)  = mean own anomaly score over the bucket, clipped at 0
    e_ij(m) = max( (log lat_ij(m) - mu_ij) / sigma_ij , 0 )     per callee j

Two corrections are applied before that becomes a transfer, because caller-side
latency confounds "my callee is slow" with "I am slow":

  common-mode rejection -- a node starved of CPU inflates ALL of its outgoing
  calls at once. Treat the shared part of positive out-edge anomalies as possible
  caller slowness and subtract it before assigning blame to callees:
    d_ij(m) = max( e_ij(m) - quantile_q({e_ik(m)}) , 0 )   (only if i has enough
    positively anomalous out-edges; otherwise d_ij = e_ij)

  callee corroboration -- a callee needs positive own evidence to accept blame;
  stronger evidence relative to the caller allows more transfer. Each node
  advertises its own score to its callers (one scalar
  per bucket, the reverse direction of the blame messages) and the caller weighs it
  against its own:
    g_ij(m) = z_j(m) / ( z_j(m) + z_i(m) + gamma )
    a_ij(m) = min(d_ij(m), e_max) * g_ij(m)

  This is a relative evidence weight, not a calibrated probability of causation.
  Without it a service that is itself slow can hand its blame to a
  perfectly healthy datastore, since its own driver spans inflate while the
  datastore's score stays near 0 -- and a service whose only callee is its datastore
  cannot use common-mode rejection to notice.  `e_max` caps a log-latency z-score
  that `sigma_floor` can otherwise blow up to tens of sigma.

    w_ij(m) = a_ij(m) / (kappa + sum_j a_ij(m))                 forward share
    r_i(m)  = kappa   / (kappa + sum_j a_ij(m))                 retained share
and then iterates
    b_i <- (1 - alpha) * z_i(m) + alpha * ( r_i(m) * b_i + sum_{u in callers} b_u * w_ui(m) )

`sum_j w_ij + r_i == 1`, so the alpha term moves mass without creating it.  An
isolated node (no callers, no callees) stays at b_i = z_i(m), since its initial
blame is its own evidence and it retains everything in every round.

Calibration windows never use more than `baseline_frac` (<= 0.5) of the pre-fault
data, so no baseline can be fitted on more than half of the normal period.
"""

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class TraceBlameConfig:
    """Hyper-parameters of the trace-blame ranker."""

    bucket_sec: int = 60          # trace bucket width
    c_min: int = 5                # min calls in a bucket for an edge to be scored
    sigma_floor: float = 0.1      # floor on the log-latency std (~10% latency)
    kappa: float = 3.0            # larger -> keep more blame locally
    alpha: float = 0.85           # propagation weight; 1-alpha restores own evidence
    rounds: int = 4               # one round can move blame one call edge downstream
    gamma: float = 4.0            # larger -> require stronger callee evidence for transfer
    e_max: float = 10.0           # cap on a single edge's log-latency z-score
    common_mode_q: float = 0.5    # quantile of a node's out-edge anomalies treated as self-slowness
    min_edges_common_mode: int = 3  # minimum POSITIVE edge anomalies for shared-slowness correction
    baseline_frac: float = 0.5    # share of the PRE-FAULT buckets used for the baseline
    min_baseline_buckets: int = 3
    agg_buckets: int = 5          # R buckets aggregated from the onset
    use_edge_latency: bool = True
    use_common_mode: bool = True
    use_callee_corroboration: bool = True
    use_edge_cap: bool = True
    use_retention: bool = True
    use_damping: bool = True

    def __post_init__(self):
        # Validate settings as soon as the config is constructed.
        if self.bucket_sec < 1:
            raise ValueError(f"bucket_sec must be >= 1, got {self.bucket_sec}")
        if self.c_min < 1:
            raise ValueError(f"c_min must be >= 1, got {self.c_min}")
        if self.sigma_floor <= 0:
            raise ValueError(f"sigma_floor must be > 0, got {self.sigma_floor}")
        if self.kappa <= 0:
            raise ValueError(f"kappa must be > 0, got {self.kappa}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.rounds < 0:
            raise ValueError(f"rounds must be >= 0, got {self.rounds}")
        if self.gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {self.gamma}")
        if self.e_max <= 0:
            raise ValueError(f"e_max must be > 0, got {self.e_max}")
        if not 0.0 <= self.common_mode_q <= 1.0:
            raise ValueError(f"common_mode_q must be in [0, 1], got {self.common_mode_q}")
        if self.min_edges_common_mode < 2:
            raise ValueError(f"min_edges_common_mode must be >= 2, got {self.min_edges_common_mode}")
        if not 0.0 < self.baseline_frac <= 0.5:
            raise ValueError(
                "baseline_frac must be in (0, 0.5]: a calibration window may not use more "
                f"than half of the pre-fault data, got {self.baseline_frac}"
            )
        if self.min_baseline_buckets < 2:
            raise ValueError(f"min_baseline_buckets must be >= 2, got {self.min_baseline_buckets}")
        if self.agg_buckets < 1:
            raise ValueError(f"agg_buckets must be >= 1, got {self.agg_buckets}")


def check_warmup_window(warmup_steps: int, pre_fault_steps: int) -> None:
    """The node-score warm-up must also stay within half of the pre-fault period."""
    # Node z-scores were computed upstream; this checks their calibration window,
    # but does not recompute the scores or fit the separate edge-latency baseline.
    if warmup_steps < 2:
        raise ValueError(f"warmup_steps must be >= 2, got {warmup_steps}")
    if pre_fault_steps < 4:
        raise ValueError(f"need at least 4 pre-fault steps, got {pre_fault_steps}")
    if warmup_steps > pre_fault_steps // 2:
        raise ValueError(
            f"warmup_steps={warmup_steps} uses more than half of the {pre_fault_steps} "
            f"pre-fault steps (max {pre_fault_steps // 2}); the calibration would not be valid"
        )


def select_baseline_buckets(pre_fault_buckets: list[int], cfg: TraceBlameConfig) -> list[int]:
    """The earliest `baseline_frac` share of the pre-fault buckets.

    Earliest rather than latest: the buckets just before injection can already carry
    the ramp-up of the fault, and using them would flatten the very anomaly we score.
    """
    ordered = sorted(pre_fault_buckets)
    n_take = int(math.floor(len(ordered) * cfg.baseline_frac))
    if n_take < cfg.min_baseline_buckets:
        raise ValueError(
            f"only {len(ordered)} pre-fault buckets available; at baseline_frac="
            f"{cfg.baseline_frac} that gives {n_take} baseline buckets, below the required "
            f"{cfg.min_baseline_buckets}. Use a shorter bucket_sec or a longer normal period."
        )
    return ordered[:n_take]


class LocalNode:
    """One node's local state. Reads only its own scores and its own outgoing calls."""

    def __init__(self, name: str, cfg: TraceBlameConfig):
        self.name = name
        self.cfg = cfg
        self.present = False
        self._score = {}                      # bucket -> own mean anomaly score
        self._edge = defaultdict(dict)        # callee -> {bucket: (calls, lat_mean)}
        self.mu = {}                          # callee -> baseline mean log-latency
        self.sigma = {}                       # callee -> baseline std log-latency
        # Working state is restarted for each time bucket. Own evidence stays
        # fixed during its rounds, while blame changes as messages arrive.
        self.z_plus = 0.0
        self.weights = {}                     # callee -> w_ij
        self.retain = 1.0
        self.blame = 0.0
        self._inbox = 0.0
        self.received = 0.0                   # blame received in the last round (diagnostics)
        self._raw_e = {}                      # callee -> raw edge anomaly this bucket
        self.attributed = {}                  # callee -> gated, common-mode-corrected anomaly

    # ---- observation (own data only) --------------------------------------
    def observe_scores(self, bucket_scores: dict[int, float]) -> None:
        # Receive only this node's column of the bucketed model scores.
        self._score = dict(bucket_scores)
        self.present = True

    def observe_edge(self, callee: str, bucket: int, calls: int, lat_mean: float) -> None:
        # The caller measured these calls. Positive latency is required for log().
        if lat_mean <= 0:
            raise ValueError(f"{self.name}->{callee} bucket {bucket}: non-positive latency {lat_mean}")
        self._edge[callee][bucket] = (int(calls), float(lat_mean))

    @property
    def callees(self) -> list[str]:
        # A callee is a dependency this node calls (the B in A -> B).
        return list(self._edge)

    # ---- calibration ------------------------------------------------------
    def calibrate(self, baseline_buckets: list[int]) -> None:
        """Fit (mu, sigma) of log latency per out-edge on the baseline buckets."""
        self.mu.clear()
        self.sigma.clear()
        for callee, series in self._edge.items():
            # Each usable bucket contributes one log(mean latency), regardless
            # of its call count. Logs express proportional latency changes.
            vals = [
                math.log(series[b][1])
                for b in baseline_buckets
                if b in series and series[b][0] >= self.cfg.c_min
            ]
            if len(vals) < self.cfg.min_baseline_buckets:
                continue  # not enough evidence to judge this edge; it never transfers blame
            arr = np.asarray(vals, dtype=float)
            self.mu[callee] = float(arr.mean())
            # Avoid making tiny latency changes look huge when normal latency
            # barely varies: enforce a minimum baseline standard deviation.
            self.sigma[callee] = float(max(arr.std(ddof=1) if len(arr) > 1 else 0.0, self.cfg.sigma_floor))

    # ---- per-bucket local step -------------------------------------------
    def edge_anomaly(self, bucket: int) -> dict[str, float]:
        """e_ij(m) for every calibrated out-edge with enough calls in this bucket."""
        if not self.cfg.use_edge_latency:
            return {}
        out = {}
        for callee, series in self._edge.items():
            if callee not in self.mu or bucket not in series:
                continue
            calls, lat = series[bucket]
            if calls < self.cfg.c_min:
                continue
            # How far above this edge's normal log latency is the current call
            # latency? Larger positive values mean more unusual slowness.
            e = (math.log(lat) - self.mu[callee]) / self.sigma[callee]
            # Normal edges are omitted, including from common-mode estimation.
            if e > 0:
                out[callee] = e
        return out

    def observe_bucket(self, bucket: int) -> None:
        """Phase 1, purely local: own score and raw per-edge anomalies for this bucket."""
        # Average first (done by bucket_mean_scores), then clip at zero.
        # Existing behavior: a missing score bucket contributes zero evidence.
        self.z_plus = max(self._score.get(bucket, 0.0), 0.0)
        self._raw_e = self.edge_anomaly(bucket)
        self.weights = {}
        self.retain = 1.0
        # Start fresh from own evidence, not the previous bucket's final blame.
        self.blame = self.z_plus
        self._inbox = 0.0
        self.received = 0.0

    def advertise(self) -> float:
        """Phase 2: the evidence this node shows its callers, so they can corroborate."""
        # Advertise the original own score, never accumulated incoming blame.
        return self.z_plus

    def _common_mode(self, e: dict[str, float]) -> float:
        """Estimate shared positive edge slowness that may come from the caller."""
        # Count anomalous edges, not all observed callees. Too few means there
        # is insufficient comparison evidence, so no shared part is subtracted.
        if len(e) < self.cfg.min_edges_common_mode:
            return 0.0
        return float(np.quantile(np.fromiter(e.values(), dtype=float), self.cfg.common_mode_q))

    def set_weights(self, callee_evidence: dict[str, float]) -> None:
        """Phase 3: turn the raw edge anomalies into transfer weights."""
        # Example: positive edge anomalies [5, 6, 10] have median 6.
        # Subtracting it leaves [0, 0, 4] as evidence against individual callees.
        shared = self._common_mode(self._raw_e) if self.cfg.use_common_mode else 0.0
        attributed = {}
        for callee, e in self._raw_e.items():
            # Remove shared slowness, discard negative results, and cap extremes.
            d = max(e - shared, 0.0)
            if self.cfg.use_edge_cap:
                d = min(d, self.cfg.e_max)
            if d <= 0.0:
                continue
            z_j = max(callee_evidence.get(callee, 0.0), 0.0)
            # A healthy-looking callee (z_j=0) gets no blame. Any positive score
            # can allow transfer; it need not exceed the caller's score.
            # Existing behavior treats missing callee evidence as zero.
            gate = (
                z_j / (z_j + self.z_plus + self.cfg.gamma)
                if self.cfg.use_callee_corroboration
                else 1.0
            )
            a = d * gate
            if a > 0.0:
                attributed[callee] = a
        # Split one unit between "keep it here" (kappa) and candidate callees.
        # For kappa=3 and attributed values [2, 1], retain=3/6 and send 2/6, 1/6.
        # No attributed evidence means retain=1 and no outgoing transfers.
        retention = self.cfg.kappa if self.cfg.use_retention else 0.0
        denom = retention + sum(attributed.values())
        if denom > 0.0:
            self.weights = {c: v / denom for c, v in attributed.items()}
            self.retain = retention / denom
        else:
            self.weights = {}
            self.retain = 1.0
        self.attributed = attributed

    # ---- message passing --------------------------------------------------
    def outgoing(self) -> dict[str, float]:
        # Send fractions of current blame, including blame received earlier.
        return {c: self.blame * w for c, w in self.weights.items()}

    def deliver(self, amount: float) -> None:
        # Collect all callers' messages before changing this node's blame.
        self._inbox += amount

    def commit(self) -> None:
        a = self.cfg.alpha if self.cfg.use_damping else 1.0
        self.received = self._inbox
        # New points = a contribution from original own evidence
        #            + alpha * (points kept from last round + incoming points).
        # received records only this round's inflow, before alpha is applied.
        self.blame = (1.0 - a) * self.z_plus + a * (self.retain * self.blame + self._inbox)
        self._inbox = 0.0


def _bucket_of_step(step_idx: int, step_offset: int, t_fault: int, bucket_sec: int) -> int:
    """Map one score index to a fault-relative bucket; currently unused."""
    return (step_idx + step_offset - t_fault) // bucket_sec


def bucket_mean_scores(
    z: np.ndarray, step_offset: int, t_fault: int, bucket_sec: int
) -> dict[int, np.ndarray]:
    """Mean of the per-step score array `z` [T, N] over each bucket. Bucket 0 starts at t_fault."""
    if z.ndim != 2:
        raise ValueError(f"z must be [T, N], got {z.shape}")
    # Restore original time, then shift so injection is time zero.
    # This assumes one step per second. With 60-second buckets, -1 covers
    # the minute before injection and 0 covers the first minute after it.
    steps = np.arange(z.shape[0]) + step_offset - t_fault
    buckets = np.floor_divide(steps, bucket_sec)
    return {int(b): z[buckets == b].mean(axis=0) for b in np.unique(buckets)}


def build_nodes(
    node_names: list[str],
    z: np.ndarray,
    present: np.ndarray,
    edge_table,
    step_offset: int,
    t_fault: int,
    cfg: TraceBlameConfig,
) -> dict[str, LocalNode]:
    """One LocalNode per registry node, each fed only its own scores and out-edges."""
    if z.shape[1] != len(node_names):
        raise ValueError(f"z has {z.shape[1]} nodes but node_names has {len(node_names)}")
    if present.shape[0] != len(node_names):
        raise ValueError(f"present has {present.shape[0]} entries but node_names has {len(node_names)}")

    # All registry nodes get an object, but only present nodes get own scores.
    per_bucket = bucket_mean_scores(z, step_offset, t_fault, cfg.bucket_sec)
    nodes = {n: LocalNode(n, cfg) for n in node_names}
    for i, name in enumerate(node_names):
        if not bool(present[i]):
            continue
        nodes[name].observe_scores({b: float(v[i]) for b, v in per_bucket.items()})

    # Attach each latency observation to its caller. Edges outside the model's
    # registry are ignored; lat_p95 and errors are not used by this algorithm.
    known = set(node_names)
    for row in edge_table.itertuples(index=False):
        if row.caller not in known or row.callee not in known:
            continue
        nodes[row.caller].observe_edge(row.callee, int(row.bucket), int(row.calls), float(row.lat_mean))
    return nodes


def propagate(nodes: dict[str, LocalNode], bucket: int, cfg: TraceBlameConfig) -> None:
    """One bucket: local observation, evidence advertisement, then K rounds of blame passing."""
    # 1. Reset points to this bucket's own evidence and measure slow call edges.
    for node in nodes.values():
        node.observe_bucket(bucket)
    # 2. Let callers check whether their callees also look abnormal.
    advertised = {name: node.advertise() for name, node in nodes.items()}
    # 3. Decide keep/send fractions once; they stay fixed throughout this bucket.
    for node in nodes.values():
        node.set_weights({c: advertised[c] for c in node.callees if c in advertised})
    for _ in range(cfg.rounds):
        # 4. Everyone sends using the PREVIOUS round's blame. Computing all
        # messages first makes the result independent of node iteration order.
        messages = {name: node.outgoing() for name, node in nodes.items()}
        for msg in messages.values():
            for callee, amount in msg.items():
                nodes[callee].deliver(amount)
        # 5. Only after all messages arrive does everyone update their points.
        for node in nodes.values():
            node.commit()


def rank_by_trace_blame(
    node_names: list[str],
    z: np.ndarray,
    present: np.ndarray,
    edge_table,
    step_offset: int,
    t_fault: int,
    onset_step: int,
    warmup_steps: int,
    cfg: TraceBlameConfig,
) -> dict:
    """Rank nodes by blame aggregated over `agg_buckets` buckets from the onset.

    z            [T, N] per-step anomaly scores (z_raw_hist), registry order
    present      [N] bool, nodes that exist in this run
    edge_table   DataFrame with bucket/caller/callee/calls/lat_mean (preprocess.trace_edges)
    step_offset  real step of z[0] (window_size + horizon - 1)
    t_fault      real step of the injection
    onset_step   real step the ranking window starts at (t_fault for the oracle onset)
    warmup_steps the warm-up the per-node z-scores were calibrated on, validated here
                 against the same "no more than half the pre-fault data" rule
    """
    # Step 1: check that the upstream node-score baseline uses an allowed window.
    check_warmup_window(warmup_steps, t_fault - step_offset)

    # Step 2: group scores by time and give each node its own scores/outgoing calls.
    nodes = build_nodes(node_names, z, present, edge_table, step_offset, t_fault, cfg)

    # Step 3: learn normal call latency from the earliest selected normal buckets.
    edge_buckets = sorted({int(b) for b in edge_table["bucket"].unique()})
    pre_fault = [b for b in edge_buckets if b < 0]  # bucket 0 starts at the injection
    baseline = select_baseline_buckets(pre_fault, cfg)
    for node in nodes.values():
        node.calibrate(baseline)

    # Step 4: investigate consecutive buckets starting with the one containing
    # onset. An onset inside a bucket includes the whole bucket. The requested
    # range is not shortened to available data; missing own scores become zero.
    onset_bucket = (onset_step - t_fault) // cfg.bucket_sec
    score_buckets = list(range(onset_bucket, onset_bucket + cfg.agg_buckets))

    acc = {n: [] for n in node_names}
    own = {n: [] for n in node_names}
    inflow = {n: [] for n in node_names}
    # Step 5: redistribute blame independently in each bucket, then record it.
    for b in score_buckets:
        propagate(nodes, b, cfg)
        for name, node in nodes.items():
            acc[name].append(node.blame)
            own[name].append(node.z_plus)
            # Last-round incoming points only, not the sum over all rounds.
            inflow[name].append(node.received)

    # Step 6: average final points over time. Absent nodes sort to the end.
    scores = np.array([float(np.mean(acc[n])) for n in node_names])
    own_mean = np.array([float(np.mean(own[n])) for n in node_names])
    scores = np.where(present, scores, -np.inf)
    # lexsort uses the LAST key first: highest blame, then highest own evidence.
    order = np.lexsort((-own_mean, -scores))  # ties broken by the node's own evidence

    # Step 7: turn points into relative shares. These are ranking weights,
    # not calibrated probabilities that a node caused the fault.
    ranked = [node_names[i] for i in order]
    clipped = np.where(present, np.maximum(scores, 0.0), 0.0)
    total = clipped.sum()
    if total > EPS:
        probs = [float(clipped[i] / total) for i in order]
    else:
        # Existing zero-evidence behavior: equal shares for present nodes.
        # If none are present, all shares are zero.
        n_present = max(int(present.sum()), 1)
        probs = [float(bool(present[i])) / n_present for i in order]

    # Diagnostics are node-name mappings; probabilities follow ranked_nodes.
    # The returned scores are unmasked averages (not the -inf used for sorting).
    return {
        "ranked_nodes": ranked,
        "probabilities": probs,
        "scores": {n: float(np.mean(acc[n])) for n in node_names},
        "own_evidence": {n: float(np.mean(own[n])) for n in node_names},
        "received_blame": {n: float(np.mean(inflow[n])) for n in node_names},
        "baseline_buckets": baseline,
        "scored_buckets": score_buckets,
        "inferred_fault": "trace_blame",
        "inferred_fault_type": "distributed trace-blame propagation",
    }
