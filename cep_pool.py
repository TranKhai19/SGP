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
from dataclasses import dataclass
from typing import Any, Callable

from river import drift, tree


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
        min_archive_samples: int = 300,
        cooldown_samples: int = 0,
        use_global_gene: bool = True,
        use_local_gene: bool = True,
    ) -> None:
        self.model_factory = model_factory or tree.HoeffdingTreeClassifier
        self.detector_factory = detector_factory or drift.binary.DDM
        self.max_pool_size = max_pool_size
        self.enable_elimination = enable_elimination
        self.probe_size = probe_size
        self.gene_threshold = gene_threshold
        self.safety_ratio = safety_ratio
        self.use_safety_gate = use_safety_gate
        self.min_archive_samples = min_archive_samples
        self.cooldown_samples = cooldown_samples
        self.use_global_gene = use_global_gene
        self.use_local_gene = use_local_gene

        self.active_model = self.model_factory()
        self.active_gene = StatisticalGene(use_global_gene, use_local_gene)
        self.active_concept_id = 0
        self.next_concept_id = 1
        self.detector = self.detector_factory()

        self.pool: list[PoolEntry] = []
        self.alarms: list[int] = []
        self.pool_reuses: int = 0
        self.evictions: int = 0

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
        self._excluded_concept_id: int | None = None

    def _archive_active(self, t: int) -> None:
        if self.active_gene.total_n < self.min_archive_samples:
            return
        self.pool.append(
            PoolEntry(
                model=self.active_model,
                gene=self.active_gene,
                concept_id=self.active_concept_id,
                created_at=t,
                last_used=t,
                usage_count=1,
            )
        )
        if self.enable_elimination and len(self.pool) > self.max_pool_size:
            lru_idx = min(range(len(self.pool)), key=lambda i: self.pool[i].last_used)
            self.pool.pop(lru_idx)
            self.evictions += 1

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

        # Stage 2: Probe-error safety gate prevents reusing stale concepts on high-D shifts
        if best_idx is not None and self.use_safety_gate:
            if self._pool_probe_errors[best_idx] > self.safety_ratio * self._shadow_errors:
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
        self._cooldown_remaining = self.cooldown_samples

    def step(self, t: int, x: dict[str, Any], y: Any) -> tuple[Any, int, bool]:
        """Prequential predict -> evaluate -> learn step."""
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
                if entry.model.predict_one(x) != y:
                    self._pool_probe_errors[idx] += 1

            self._shadow_model.learn_one(x, y)
            assert self._probe_gene is not None
            self._probe_gene.update(x, y)
            self._probe_buffer.append((x, y))
            self._probe_count += 1

            if self._probe_count >= self.probe_size:
                self._finalize_probe(t)

            return best_pred, error, False

        # Normal operating mode
        y_pred = self.active_model.predict_one(x)
        error = 0 if y_pred == y else 1
        self.active_model.learn_one(x, y)
        self.active_gene.update(x, y)

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return y_pred, error, False

        self.detector.update(error)
        drifted = bool(self.detector.drift_detected)
        if drifted:
            self.alarms.append(t)
            self._start_probe(t)

        return y_pred, error, drifted
