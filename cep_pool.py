"""Concept-Evolution Pool (CEP) classifier with O(1) statistical genes.

Maintains a pool of archived (model, gene) pairs for recurring concept drift.
Each StatisticalGene tracks O(1)-updated Welford mean/std statistics:
- Global gene: marginal feature distribution P(X)
- Local gene: class-conditional feature distributions P(X | Y) and class priors P(Y)

When drift is detected, the active (model, gene) is archived in the pool and a
short probe window compares candidate pool models against a freshly initialized
shadow model using normalized Gaussian Wasserstein-2 gene distance. Matching
concepts are reactivated instead of relearning from scratch, followed by a
post-adaptation cooldown window to suppress transient repeated alarms.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from river import drift, tree

_UNSET = object()


class EWMAStat:
    """O(1) exponentially weighted moving mean/std for unlabeled feature tracking under delay."""

    __slots__ = ("alpha", "n", "mean", "var")

    def __init__(self, alpha: float = 0.02) -> None:
        self.alpha: float = alpha
        self.n: int = 0
        self.mean: float = 0.0
        self.var: float = 0.0

    def update(self, value: float) -> None:
        self.n += 1
        if self.n == 1:
            self.mean = value
            self.var = 0.0
        else:
            a = self.alpha
            diff = value - self.mean
            self.mean = self.mean + a * diff
            self.var = (1.0 - a) * (self.var + a * diff * diff)

    @property
    def std(self) -> float:
        return math.sqrt(max(0.0, self.var))


class RunningStat:
    """Welford's O(1) online mean and variance estimator."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self) -> None:
        self.n: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        n = self.n + 1
        self.n = n
        delta = value - self.mean
        mean = self.mean + delta / n
        self.mean = mean
        self.m2 += delta * (value - mean)

    @property
    def variance(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0


def _gaussian_w2_normalized(s1: RunningStat, s2: RunningStat, eps: float = 1e-6) -> float:
    """Scale-normalized 1D Gaussian Wasserstein-2 distance."""
    w2 = math.hypot(s1.mean - s2.mean, s1.std - s2.std)
    scale = max(s1.std + s2.std, abs(s1.mean) + abs(s2.mean), 1.0) + eps
    return w2 / scale


class StatisticalGene:
    """Lightweight O(1)-updated statistical fingerprint of a concept."""

    __slots__ = (
        "use_global_gene",
        "use_local_gene",
        "total_n",
        "global_stats",
        "class_counts",
        "class_stats",
    )

    def __init__(
        self,
        use_global_gene: bool = True,
        use_local_gene: bool = True,
    ) -> None:
        self.use_global_gene = use_global_gene
        self.use_local_gene = use_local_gene
        self.total_n: int = 0
        self.global_stats: dict[str, RunningStat] = {}
        self.class_counts: dict[Any, int] = {}
        self.class_stats: dict[Any, dict[str, RunningStat]] = {}

    def update(self, x: dict[str, Any], y: Any) -> None:
        self.total_n += 1
        self.class_counts[y] = self.class_counts.get(y, 0) + 1
        use_g = self.use_global_gene
        use_l = self.use_local_gene
        if not use_g and not use_l:
            return

        g_stats = self.global_stats
        c_stats = self.class_stats.get(y)
        if use_l and c_stats is None:
            c_stats = {}
            self.class_stats[y] = c_stats

        for feat, val in x.items():
            if isinstance(val, (int, float)):
                fval = float(val)
            else:
                continue

            if use_g:
                gs = g_stats.get(feat)
                if gs is None:
                    gs = RunningStat()
                    g_stats[feat] = gs
                gs.update(fval)

            if use_l and c_stats is not None:
                ls = c_stats.get(feat)
                if ls is None:
                    ls = RunningStat()
                    c_stats[feat] = ls
                ls.update(fval)

    def distance(self, other: StatisticalGene) -> float:
        """Compute symmetric normalized distance between two concept genes."""
        components: list[float] = []

        if self.use_global_gene and other.use_global_gene:
            common_feats = self.global_stats.keys() & other.global_stats.keys()
            if common_feats:
                g_dists = [
                    _gaussian_w2_normalized(self.global_stats[f], other.global_stats[f])
                    for f in common_feats
                ]
                components.append(sum(g_dists) / len(g_dists))

        if self.use_local_gene and other.use_local_gene:
            all_classes = self.class_counts.keys() | other.class_counts.keys()
            if all_classes and self.total_n > 0 and other.total_n > 0:
                prior_dist = 0.5 * sum(
                    abs(
                        self.class_counts.get(c, 0) / self.total_n
                        - other.class_counts.get(c, 0) / other.total_n
                    )
                    for c in all_classes
                )

                cond_dists: list[float] = []
                for c in self.class_stats.keys() & other.class_stats.keys():
                    c_feats = self.class_stats[c].keys() & other.class_stats[c].keys()
                    for f in c_feats:
                        cond_dists.append(
                            _gaussian_w2_normalized(
                                self.class_stats[c][f], other.class_stats[c][f]
                            )
                        )
                cond_mean = sum(cond_dists) / len(cond_dists) if cond_dists else 1.0
                # Weight class-conditional gene heavily since real drift alters P(X|Y)
                components.append(0.25 * prior_dist + 0.75 * cond_mean)

        if not components:
            return 1.0
        if len(components) == 2:
            # 0.25 Global + 0.75 Local so real concept drift P(Y|X) is sharply distinguished
            return 0.25 * components[0] + 0.75 * components[1]
        return components[0]


@dataclass
class PoolEntry:
    model: Any
    gene: StatisticalGene
    concept_id: int
    created_at: int
    last_used: int
    usage_count: int = 1
    self_dist: RunningStat = field(default_factory=RunningStat)


class CEPPoolClassifier:
    """CEP-style Evolutionary Model Pool for Recurring Concept Drift."""

    def __init__(
        self,
        model_factory: Callable[[], Any] | None = None,
        detector_factory: Callable[[], Any] | None = None,
        max_pool_size: int = 5,
        enable_elimination: bool = True,
        probe_size: int = 80,
        gene_threshold: float = 0.15,
        safety_ratio: float = 0.95,
        use_safety_gate: bool = True,
        use_mcnemar_gate: bool = True,
        mcnemar_z: float = 1.64,
        min_archive_samples: int = 300,
        cooldown_samples: int = 0,
        use_global_gene: bool = True,
        use_local_gene: bool = True,
        proactive_enabled: bool = True,
        proactive_delay_trigger: int = 30,
        ewma_alpha: float = 0.02,
        proactive_z: float = 3.0,
        proactive_min_div: float = 0.025,
        proactive_ratio: float = 0.60,
        scan_stride: int = 5,
        proactive_persist: int = 4,
        proactive_cooldown: int = 300,
        verify_proactive: bool = True,
        verify_size: int = 80,
        max_alarm_history: int | None = None,
    ) -> None:
        self.model_factory = model_factory or tree.HoeffdingTreeClassifier
        self.detector_factory = detector_factory or drift.binary.DDM
        self.max_pool_size = max_pool_size
        self.enable_elimination = enable_elimination
        self.probe_size = probe_size
        self.gene_threshold = gene_threshold
        self.safety_ratio = safety_ratio
        self.use_safety_gate = use_safety_gate
        self.use_mcnemar_gate = use_mcnemar_gate
        self.mcnemar_z = mcnemar_z
        self.min_archive_samples = min_archive_samples
        self.cooldown_samples = cooldown_samples
        self.use_global_gene = use_global_gene
        self.use_local_gene = use_local_gene
        self.proactive_enabled = proactive_enabled
        self.proactive_delay_trigger = proactive_delay_trigger
        self.ewma_alpha = ewma_alpha
        self.proactive_z = proactive_z
        self.proactive_min_div = proactive_min_div
        self.proactive_ratio = proactive_ratio
        self.scan_stride = max(1, int(scan_stride))
        self.proactive_persist = proactive_persist
        self.proactive_cooldown = proactive_cooldown
        self.verify_proactive = verify_proactive
        self.verify_size = verify_size
        self.max_alarm_history = max_alarm_history

        self.active_model = self.model_factory()
        self.active_gene = StatisticalGene(use_global_gene, use_local_gene)
        self.active_concept_id = 0
        self.next_concept_id = 1
        self.detector = self.detector_factory()

        self.pool: list[PoolEntry] = []
        self.alarms: list[int] | deque[int] = (
            deque(maxlen=max_alarm_history) if max_alarm_history is not None else []
        )
        self.pool_reuses: int = 0
        self.evictions: int = 0
        self.proactive_switches: int = 0
        self.verify_confirmed: int = 0
        self.verify_rollbacks: int = 0
        self.verify_spawns: int = 0
        self.stale_labels_routed: int = 0
        self.stale_labels_dropped: int = 0
        self.stale_labels_misrouted: int = 0

        # Optional post-adaptation cooldown (0 by default with asymmetric warm-start reset)
        self._cooldown_remaining: int = 0

        # Probe-phase state after drift detection
        self._in_probe: bool = False
        self._probe_count: int = 0
        self._probe_buffer: list[tuple[dict[str, Any], Any]] = []
        self._probe_gene: StatisticalGene | None = None
        self._shadow_model: Any = None
        self._shadow_errors: int = 0
        self._shadow_err_seq: list[int] = []
        self._pool_probe_errors: list[int] = []
        self._pool_n10: list[int] = []
        self._pool_n01: list[int] = []
        self._excluded_concept_id: int | None = None

        # Auto-activated unsupervised global-gene tracker for delayed feedback (d >= trigger)
        self._unlab_n: int = 0
        self._labeled_n: int = 0
        self._unlab_stats: dict[str, EWMAStat] = {}
        self._active_self_dist = RunningStat()
        self._pro_cand_cid: int | None = None
        self._pro_streak: int = 0
        self._pro_cd_rem: int = 0
        self._pro_blocked_cids: set[int] = set()
        self.last_proactive_switch_t: int = -1
        self.last_switch_t: int = -1

        # Tentative proactive switch verification state (breaks Reset-Blindness Trap)
        self._in_verify: bool = False
        self._verify_count: int = 0
        self._verify_buffer: list[tuple[dict[str, Any], Any]] = []
        self._verify_gene: StatisticalGene | None = None
        self._tent_prev_entry: PoolEntry | None = None
        self._tent_cand_entry: PoolEntry | None = None
        self._tent_shadow_model: Any = None
        self._tent_cand_errors: int = 0
        self._tent_prev_errors: int = 0
        self._tent_shadow_errors: int = 0
        self._tent_shadow_err_seq: list[int] = []
        self._active_from_shadow: bool = False

    @staticmethod
    def _mcnemar_significant(n10: int, n01: int, z_crit: float = 1.64, alpha: float = 0.05) -> bool:
        """One-sided paired McNemar/sign test: exact binomial for n < 20, Yates-corrected z for n >= 20."""
        n = n10 + n01
        if n == 0 or n10 <= n01:
            return False
        if n < 20:
            # Exact one-sided binomial p-value P(Bin(n, 0.5) >= n10)
            p_val = sum(math.comb(n, k) for k in range(n10, n + 1)) / (1 << n)
            return p_val <= alpha
        # Yates continuity-corrected one-sided z-statistic
        return (n10 - n01 - 1.0) >= z_crit * math.sqrt(n)

    def _insert_pool_entry(self, entry: PoolEntry) -> None:
        if entry.gene.total_n < self.min_archive_samples:
            return
        self.pool.append(entry)
        if self.enable_elimination and len(self.pool) > self.max_pool_size:
            lru_idx = min(range(len(self.pool)), key=lambda i: self.pool[i].last_used)
            evicted = self.pool.pop(lru_idx)
            self._pro_blocked_cids.discard(evicted.concept_id)
            self.evictions += 1

    def _archive_active(self, t: int) -> None:
        if self.active_gene.total_n < self.min_archive_samples:
            return
        self._insert_pool_entry(
            PoolEntry(
                model=self.active_model,
                gene=self.active_gene,
                concept_id=self.active_concept_id,
                created_at=t,
                last_used=t,
                usage_count=1,
                self_dist=self._active_self_dist,
            )
        )

    def _start_probe(self, t: int) -> None:
        self._excluded_concept_id = self.active_concept_id
        self._archive_active(t)
        self._in_probe = True
        self._probe_count = 0
        self._probe_buffer = []
        self._probe_gene = StatisticalGene(self.use_global_gene, self.use_local_gene)
        self._shadow_model = self.model_factory()
        self._shadow_errors = 0
        self._shadow_err_seq = []
        self._pool_probe_errors = [0] * len(self.pool)
        self._pool_n10 = [0] * len(self.pool)
        self._pool_n01 = [0] * len(self.pool)
        self.detector = self.detector_factory()

    def _finalize_probe(self, t: int) -> None:
        assert self._probe_gene is not None

        # Stage 1: Gene-guided candidate selection (closest eligible archived concept)
        best_idx: int | None = None
        best_dist = float("inf")

        for idx, entry in enumerate(self.pool):
            if entry.concept_id == self._excluded_concept_id:
                continue
            gene_dist = self._probe_gene.distance(entry.gene)
            if gene_dist <= self.gene_threshold and gene_dist < best_dist:
                best_dist = gene_dist
                best_idx = idx

        # Stage 2: Probe-error + exact/Yates one-sided paired McNemar statistical safety gate
        if best_idx is not None and self.use_safety_gate:
            if self._pool_probe_errors[best_idx] > self.safety_ratio * self._shadow_errors:
                best_idx = None
            elif self.use_mcnemar_gate:
                n10 = self._pool_n10[best_idx]  # shadow wrong, candidate right
                n01 = self._pool_n01[best_idx]  # shadow right, candidate wrong
                if not self._mcnemar_significant(n10, n01, z_crit=self.mcnemar_z):
                    best_idx = None

        # Asymmetric detector reset:
        # - On reuse: clean reset so DDM's built-in warm-start avoids p_min ~= 0 alarm cascades
        # - On spawn: warm-start DDM with shadow probe errors so error statistics stay continuous
        self.detector = self.detector_factory()
        if best_idx is not None:
            reused = self.pool.pop(best_idx)
            reused.last_used = t
            reused.usage_count += 1
            self.active_model = reused.model
            self.active_gene = reused.gene
            self.active_concept_id = reused.concept_id
            self._active_self_dist = reused.self_dist
            self._active_from_shadow = False
            self.pool_reuses += 1
            for px, py in self._probe_buffer:
                self.active_model.learn_one(px, py)
                self.active_gene.update(px, py)
        else:
            self.active_model = self._shadow_model
            self.active_gene = self._probe_gene
            self.active_concept_id = self.next_concept_id
            self.next_concept_id += 1
            self._active_self_dist = RunningStat()
            self._active_from_shadow = True
            for pe in self._shadow_err_seq:
                self.detector.update(pe)

        self._pro_blocked_cids.clear()
        self.last_switch_t = t

        self._in_probe = False
        self._probe_buffer = []
        self._probe_gene = None
        self._shadow_model = None
        self._shadow_err_seq = []
        self._pool_probe_errors = []
        self._pool_n10 = []
        self._pool_n01 = []
        self._cooldown_remaining = self.cooldown_samples

    def _unlab_global_distance(self, gene: StatisticalGene) -> float:
        common = self._unlab_stats.keys() & gene.global_stats.keys()
        if not common:
            return 1.0
        tot = 0.0
        for f in common:
            s1 = self._unlab_stats[f]
            s2 = gene.global_stats[f]
            sd1, sd2 = s1.std, s2.std
            w2 = math.hypot(s1.mean - s2.mean, sd1 - sd2)
            scale = max(sd1 + sd2, abs(s1.mean) + abs(s2.mean), 1.0) + 1e-6
            tot += w2 / scale
        return tot / len(common)

    def observe_and_predict(self, t: int, x: dict[str, Any]) -> tuple[Any, bool, int]:
        """Predict at arrival time t using ONLY unlabeled x_t (zero label leakage).

        When label latency is detected automatically (unlab_n - labeled_n >= trigger),
        tracks an O(F) EWMA global gene over x_t and proactively reactivates an archived
        specialist if P_t(X) departs >3 sigma from the active concept and matches an
        archived concept with clear relative margin (d* <= gamma * d_act) for M steps.
        """
        self._unlab_n += 1
        proactive_drifted = False
        in_delay = (self._unlab_n - self._labeled_n) >= self.proactive_delay_trigger

        if self.proactive_enabled and self.use_global_gene and in_delay:
            for feat, val in x.items():
                if isinstance(val, (int, float)):
                    st = self._unlab_stats.get(feat)
                    if st is None:
                        st = EWMAStat(self.ewma_alpha)
                        self._unlab_stats[feat] = st
                    st.update(float(val))

            if self._pro_cd_rem > 0:
                self._pro_cd_rem -= 1
            elif (self._unlab_n % self.scan_stride) == 0:
                min_sd_obs = max(20, 100 // self.scan_stride)
                if (
                    not self._in_probe
                    and not self._in_verify
                    and self._unlab_n >= 50
                    and self.active_gene.total_n >= self.min_archive_samples
                    and self.pool
                ):
                    d_act = self._unlab_global_distance(self.active_gene)
                    sd_stat = self._active_self_dist
                    div_thresh = (
                        max(self.proactive_min_div, sd_stat.mean + self.proactive_z * sd_stat.std)
                        if sd_stat.n >= min_sd_obs
                        else max(self.proactive_min_div, 0.04)
                    )
                    if d_act > div_thresh:
                        best_idx: int | None = None
                        best_d = float("inf")
                        for idx, entry in enumerate(self.pool):
                            if entry.gene.total_n < self.min_archive_samples:
                                continue
                            if entry.concept_id in self._pro_blocked_cids:
                                continue
                            d_i = self._unlab_global_distance(entry.gene)
                            if d_i < best_d:
                                best_d = d_i
                                best_idx = idx
                        if best_idx is not None and best_d <= self.proactive_ratio * d_act:
                            cand_cid = self.pool[best_idx].concept_id
                            if cand_cid == self._pro_cand_cid:
                                self._pro_streak += 1
                            else:
                                self._pro_cand_cid = cand_cid
                                self._pro_streak = 1
                            if self._pro_streak >= self.proactive_persist:
                                # Pop target FIRST so archiving outgoing model can never evict target
                                self.alarms.append(t)
                                reused = self.pool.pop(best_idx)
                                prev_entry = PoolEntry(
                                    model=self.active_model,
                                    gene=self.active_gene,
                                    concept_id=self.active_concept_id,
                                    created_at=t,
                                    last_used=t,
                                    usage_count=1,
                                    self_dist=self._active_self_dist,
                                )
                                reused.last_used = t
                                reused.usage_count += 1
                                self.active_model = reused.model
                                self.active_gene = reused.gene
                                self.active_concept_id = reused.concept_id
                                self._active_self_dist = reused.self_dist
                                self._active_from_shadow = False
                                self.proactive_switches += 1
                                self.last_proactive_switch_t = t
                                self.last_switch_t = t
                                self.detector = self.detector_factory()
                                self._pro_cand_cid = None
                                self._pro_streak = 0
                                self._pro_cd_rem = self.proactive_cooldown
                                proactive_drifted = True

                                if self.verify_proactive:
                                    # Enter TENTATIVE state: keep prev & cand frozen until W_v delayed labels verify
                                    self._in_verify = True
                                    self._verify_count = 0
                                    self._verify_buffer = []
                                    self._verify_gene = StatisticalGene(
                                        self.use_global_gene, self.use_local_gene
                                    )
                                    self._tent_prev_entry = prev_entry
                                    self._tent_cand_entry = reused
                                    self._tent_shadow_model = self.model_factory()
                                    self._tent_cand_errors = 0
                                    self._tent_prev_errors = 0
                                    self._tent_shadow_errors = 0
                                    self._tent_shadow_err_seq = []
                                else:
                                    self._insert_pool_entry(prev_entry)
                                    self.pool_reuses += 1
                        else:
                            self._pro_cand_cid = None
                            self._pro_streak = 0
                    else:
                        self._active_self_dist.update(d_act)
                        self._pro_cand_cid = None
                        self._pro_streak = 0
                elif (
                    not self._in_probe
                    and not self._in_verify
                    and self._unlab_n >= 50
                    and self.active_gene.total_n >= 100
                ):
                    self._active_self_dist.update(self._unlab_global_distance(self.active_gene))

        if self._in_verify:
            # Preserve exact prediction provenance: return the concept_id of the model that
            # actually produced best_pred (-1 denotes the transient shadow model).
            if self._verify_count < 15:
                return self.active_model.predict_one(x), proactive_drifted, self.active_concept_id
            assert self._tent_prev_entry is not None
            best_pred = self.active_model.predict_one(x)
            best_cid = self.active_concept_id
            best_err = self._tent_cand_errors
            if self._tent_prev_errors < best_err:
                best_err = self._tent_prev_errors
                best_pred = self._tent_prev_entry.model.predict_one(x)
                best_cid = self._tent_prev_entry.concept_id
            if self._tent_shadow_errors < best_err:
                best_pred = self._tent_shadow_model.predict_one(x)
                best_cid = -1
            return best_pred, proactive_drifted, best_cid

        if self._in_probe:
            best_pred = self._shadow_model.predict_one(x)
            best_cid = -1
            best_err_so_far = self._shadow_errors
            for idx, entry in enumerate(self.pool):
                if entry.concept_id == self._excluded_concept_id:
                    continue
                if self._pool_probe_errors[idx] < best_err_so_far:
                    best_err_so_far = self._pool_probe_errors[idx]
                    best_pred = entry.model.predict_one(x)
                    best_cid = entry.concept_id
            return best_pred, proactive_drifted, best_cid

        return self.active_model.predict_one(x), proactive_drifted, self.active_concept_id

    def _finalize_verify(self, t: int) -> None:
        """Resolve tentative proactive switch after W_v post-switch labels arrive:
        1. CONFIRM cand if cand beats prev and passes safety gate against fresh shadow.
        2. ROLLBACK to prev if prev beats cand and passes safety gate against fresh shadow.
        3. REJECT & SPAWN shadow otherwise (escapes Reset-Blindness Trap on P(Y|X) flips).
        """
        assert self._tent_prev_entry is not None
        assert self._tent_cand_entry is not None
        assert self._verify_gene is not None

        prev_entry = self._tent_prev_entry
        cand_entry = self._tent_cand_entry
        # In verification, cand only needs to match or beat the cold-start shadow tree;
        # genuine traps (flipped P(Y|X)) fail by a wide margin (err_cand >> err_sh).
        sh_limit = self._tent_shadow_errors

        self.detector = self.detector_factory()
        if self._tent_cand_errors <= self._tent_prev_errors and self._tent_cand_errors <= sh_limit:
            # Case 1: CONFIRM proactive reactivation
            self._insert_pool_entry(prev_entry)
            self.active_model = cand_entry.model
            self.active_gene = cand_entry.gene
            self.active_concept_id = cand_entry.concept_id
            self._active_self_dist = cand_entry.self_dist
            self._active_from_shadow = False
            for vx, vy in self._verify_buffer:
                self.active_model.learn_one(vx, vy)
                self.active_gene.update(vx, vy)
            self.pool_reuses += 1
            self.verify_confirmed += 1
            self._pro_blocked_cids.clear()
        elif (
            self._tent_prev_errors < self._tent_cand_errors
            and self._tent_prev_errors <= self.safety_ratio * self._tent_shadow_errors
        ):
            # Case 2: ROLLBACK to previous model; return cand uncorrupted to pool and keep cand blocked
            self._insert_pool_entry(cand_entry)
            self.active_model = prev_entry.model
            self.active_gene = prev_entry.gene
            self.active_concept_id = prev_entry.concept_id
            self._active_self_dist = prev_entry.self_dist
            self._active_from_shadow = False
            for vx, vy in self._verify_buffer:
                self.active_model.learn_one(vx, vy)
                self.active_gene.update(vx, vy)
            self.verify_rollbacks += 1
            self._pro_blocked_cids.add(cand_entry.concept_id)
        else:
            # Case 3: REJECT & SPAWN fresh shadow model; return both cand and prev uncorrupted
            # and keep cand_cid blocked for this newly spawned regime to prevent P(X)-collision ping-pong.
            self._insert_pool_entry(cand_entry)
            self._insert_pool_entry(prev_entry)
            self.active_model = self._tent_shadow_model
            self.active_gene = self._verify_gene
            self.active_concept_id = self.next_concept_id
            self.next_concept_id += 1
            self._active_self_dist = RunningStat()
            self._active_from_shadow = True
            for pe in self._tent_shadow_err_seq:
                self.detector.update(pe)
            self.verify_spawns += 1
            self._pro_blocked_cids = {cand_entry.concept_id}

        # Keep blocked set strictly bounded to IDs currently present in the pool
        pool_cids = {e.concept_id for e in self.pool}
        self._pro_blocked_cids &= pool_cids

        self._in_verify = False
        self._verify_count = 0
        self._verify_buffer = []
        self._verify_gene = None
        self._tent_prev_entry = None
        self._tent_cand_entry = None
        self._tent_shadow_model = None
        self._tent_shadow_err_seq = []

    def _route_stale_label(self, emit_cid: int, x: dict[str, Any], y: Any) -> bool:
        """Route a stale label strictly to its originating concept, or drop if evicted/transient/frozen."""
        if emit_cid < 0:
            self.stale_labels_dropped += 1
            return False
        # During tentative verification, both h_prev and h_cand remain strictly frozen so
        # pre-switch trap-transition labels [t_trap, t_sw) cannot contaminate h_prev.
        if self._in_verify and (
            (self._tent_prev_entry is not None and self._tent_prev_entry.concept_id == emit_cid)
            or self.active_concept_id == emit_cid
        ):
            self.stale_labels_dropped += 1
            return False
        if self._tent_prev_entry is not None and self._tent_prev_entry.concept_id == emit_cid:
            self._tent_prev_entry.model.learn_one(x, y)
            self._tent_prev_entry.gene.update(x, y)
            self.stale_labels_routed += 1
            return True
        for entry in self.pool:
            if entry.concept_id == emit_cid:
                entry.model.learn_one(x, y)
                entry.gene.update(x, y)
                self.stale_labels_routed += 1
                return True
        if self.active_concept_id == emit_cid and not self._in_verify and not self._in_probe:
            self.active_model.learn_one(x, y)
            self.active_gene.update(x, y)
            self.stale_labels_routed += 1
            return True
        # Originating concept was evicted (or currently frozen): drop safely, never misroute
        self.stale_labels_dropped += 1
        return False

    def update_delayed_label(
        self,
        t_now: int,
        emit_t: int,
        x: dict[str, Any],
        y: Any,
        emit_cid: int,
        emit_pred: Any = _UNSET,
    ) -> bool:
        """Process a delayed label arriving at t_now for an event emitted at emit_t.

        1. Stale-label isolation: labels emitted before the latest proactive switch (emit_t < last_proactive_switch_t)
           are strictly routed back to emit_cid or explicitly dropped if evicted—never entering verification or active step.
        2. Verification window: post-switch labels (emit_t >= last_proactive_switch_t) score {cand, prev, shadow}
           while keeping cand and prev frozen.
        3. Historical prequential error: when emit_pred is supplied in normal mode, the detector receives the true
           event-time prediction error e_emit = I(emit_pred != y), NOT a re-predicted arrival-time error.
        """
        self._labeled_n += 1
        if emit_t < self.last_proactive_switch_t:
            self._route_stale_label(emit_cid, x, y)
            return False

        if self._in_verify:
            assert self._tent_prev_entry is not None
            assert self._verify_gene is not None
            if self.active_model.predict_one(x) != y:
                self._tent_cand_errors += 1
            if self._tent_prev_entry.model.predict_one(x) != y:
                self._tent_prev_errors += 1
            sh_err = 0 if self._tent_shadow_model.predict_one(x) == y else 1
            self._tent_shadow_errors += sh_err
            self._tent_shadow_err_seq.append(sh_err)

            self._tent_shadow_model.learn_one(x, y)
            self._verify_gene.update(x, y)
            self._verify_buffer.append((x, y))
            self._verify_count += 1

            if self._verify_count >= self.verify_size:
                self._finalize_verify(t_now)
            return False

        # Outside verification: if label was emitted before the latest supervised switch by a
        # different concept (or transient shadow), route/drop instead of feeding active detector.
        if not self._in_probe and emit_t < self.last_switch_t and emit_cid != self.active_concept_id:
            self._route_stale_label(emit_cid, x, y)
            return False

        # Post-switch label whose prediction provenance came from a different model during the
        # in-flight verification/probe gap: still train active model on this post-switch sample,
        # but do NOT feed a foreign model's e_emit into the active model's drift detector.
        same_model = (emit_cid == self.active_concept_id) or (
            emit_cid == -1 and self._active_from_shadow
        )
        _, _, drifted = self.step(
            t_now, x, y, emit_pred=emit_pred, update_detector=same_model
        )
        return drifted

    def step(
        self,
        t: int,
        x: dict[str, Any],
        y: Any,
        emit_pred: Any = _UNSET,
        update_detector: bool = True,
    ) -> tuple[Any, int, bool]:
        """Prequential predict -> evaluate -> learn step.

        When emit_pred is passed (delayed feedback), the supervised detector receives the
        original event-time error e_emit = I(emit_pred != y) rather than re-predicting at arrival.
        """
        if self._in_probe:
            best_pred = self._shadow_model.predict_one(x)
            best_err_so_far = self._shadow_errors
            for idx, entry in enumerate(self.pool):
                if entry.concept_id == self._excluded_concept_id:
                    continue
                if self._pool_probe_errors[idx] < best_err_so_far:
                    best_err_so_far = self._pool_probe_errors[idx]
                    best_pred = entry.model.predict_one(x)

            error = 0 if best_pred == y else 1

            sh_err = 0 if self._shadow_model.predict_one(x) == y else 1
            self._shadow_errors += sh_err
            self._shadow_err_seq.append(sh_err)
            for idx, entry in enumerate(self.pool):
                c_err = 0 if entry.model.predict_one(x) == y else 1
                if c_err:
                    self._pool_probe_errors[idx] += 1
                if sh_err == 1 and c_err == 0:
                    self._pool_n10[idx] += 1
                elif sh_err == 0 and c_err == 1:
                    self._pool_n01[idx] += 1

            self._shadow_model.learn_one(x, y)
            assert self._probe_gene is not None
            self._probe_gene.update(x, y)
            self._probe_buffer.append((x, y))
            self._probe_count += 1

            if self._probe_count >= self.probe_size:
                self._finalize_probe(t)

            return best_pred, error, False

        # Normal operating mode: use true event-time prediction error e_emit when supplied
        y_pred = self.active_model.predict_one(x) if emit_pred is _UNSET else emit_pred
        error = 0 if y_pred == y else 1
        self.active_model.learn_one(x, y)
        self.active_gene.update(x, y)

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return y_pred, error, False

        if not update_detector:
            return y_pred, error, False

        self.detector.update(error)
        drifted = bool(self.detector.drift_detected)
        if drifted:
            self.alarms.append(t)
            self._start_probe(t)

        return y_pred, error, drifted


class ErrorPoolClassifier(CEPPoolClassifier):
    """CPF-style error-only model pool baseline (no statistical genes, lowest probe error)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["use_global_gene"] = False
        kwargs["use_local_gene"] = False
        kwargs["proactive_enabled"] = False
        super().__init__(*args, **kwargs)

    def _finalize_probe(self, t: int) -> None:
        best_idx: int | None = None
        best_err = float("inf")
        for idx, entry in enumerate(self.pool):
            if entry.concept_id == self._excluded_concept_id:
                continue
            pe = self._pool_probe_errors[idx]
            if pe <= self.safety_ratio * self._shadow_errors and pe < best_err:
                best_err = pe
                best_idx = idx

        self.detector = self.detector_factory()
        if best_idx is not None:
            reused = self.pool.pop(best_idx)
            reused.last_used = t
            reused.usage_count += 1
            self.active_model = reused.model
            self.active_gene = reused.gene
            self.active_concept_id = reused.concept_id
            self.pool_reuses += 1
            for px, py in self._probe_buffer:
                self.active_model.learn_one(px, py)
                self.active_gene.total_n += 1
        else:
            self.active_model = self._shadow_model
            self.active_gene = self._probe_gene
            self.active_concept_id = self.next_concept_id
            self.next_concept_id += 1
            for pe in self._shadow_err_seq:
                self.detector.update(pe)

        self._in_probe = False
        self._probe_buffer = []
        self._probe_gene = None
        self._shadow_model = None
        self._shadow_err_seq = []
        self._pool_probe_errors = []
        self._pool_n10 = []
        self._pool_n01 = []
        self._cooldown_remaining = self.cooldown_samples


class CentroidPoolClassifier(CEPPoolClassifier):
    """RCD-style P(X)-only feature-mean centroid pool baseline (no P(X|Y), no safety gate)."""

    def __init__(self, *args: Any, centroid_threshold: float = 0.15, **kwargs: Any) -> None:
        kwargs["use_global_gene"] = True
        kwargs["use_local_gene"] = False
        kwargs["use_safety_gate"] = False
        kwargs["proactive_enabled"] = False
        kwargs["gene_threshold"] = centroid_threshold
        super().__init__(*args, **kwargs)

    @staticmethod
    def _centroid_distance(g1: StatisticalGene, g2: StatisticalGene) -> float:
        common = g1.global_stats.keys() & g2.global_stats.keys()
        if not common:
            return 1.0
        tot = 0.0
        for f in common:
            m1, m2 = g1.global_stats[f].mean, g2.global_stats[f].mean
            tot += abs(m1 - m2) / (max(abs(m1) + abs(m2), 1.0) + 1e-6)
        return tot / len(common)

    def _finalize_probe(self, t: int) -> None:
        assert self._probe_gene is not None
        best_idx: int | None = None
        best_d = float("inf")
        for idx, entry in enumerate(self.pool):
            if entry.concept_id == self._excluded_concept_id:
                continue
            d = self._centroid_distance(self._probe_gene, entry.gene)
            if d <= self.gene_threshold and d < best_d:
                best_d = d
                best_idx = idx

        self.detector = self.detector_factory()
        if best_idx is not None:
            reused = self.pool.pop(best_idx)
            reused.last_used = t
            reused.usage_count += 1
            self.active_model = reused.model
            self.active_gene = reused.gene
            self.active_concept_id = reused.concept_id
            self.pool_reuses += 1
            for px, py in self._probe_buffer:
                self.active_model.learn_one(px, py)
                self.active_gene.update(px, py)
        else:
            self.active_model = self._shadow_model
            self.active_gene = self._probe_gene
            self.active_concept_id = self.next_concept_id
            self.next_concept_id += 1
            for pe in self._shadow_err_seq:
                self.detector.update(pe)

        self._in_probe = False
        self._probe_buffer = []
        self._probe_gene = None
        self._shadow_model = None
        self._shadow_err_seq = []
        self._pool_probe_errors = []
        self._pool_n10 = []
        self._pool_n01 = []
        self._cooldown_remaining = self.cooldown_samples
