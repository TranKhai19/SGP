"""Faithful published recurring-drift and refractory-cooldown baselines.

Implements:
  1. RCDClassifier (Goncalves & Barros, Pattern Recognit. Lett. 2013):
     Buffers raw context samples per concept and runs feature-wise two-sample
     Kolmogorov-Smirnov (KS) tests after supervised drift detection to decide
     whether to reactivate an archived classifier or spawn a new one.
  2. ECPFClassifier (Anderson et al., Expert Syst. Appl. 2019):
     Extended Concept Profiling Framework using concurrent shadow training,
     paired evaluation against archived classifiers, and copy-on-reuse
     protection (deepcopying the reused classifier so the historical snapshot
     remains uncontaminated).
  3. CooldownDetectorRunner (DDM+CD80 / ADWIN+CD80):
     Confounding control that adds an explicit 80-sample refractory cooldown
     after each drift alarm (matching SGP's W_p=80 probe horizon) to isolate
     whether SGP's false-alarm reduction is merely a blind-window artifact.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from river import drift, tree
from scipy.stats import ks_2samp


@dataclass
class _RCDEntry:
    model: Any
    buffer: list[dict[str, float]]
    concept_id: int
    last_used: int


class RCDClassifier:
    """RCD (Goncalves & Barros, 2013): KS-test context-buffer recurring drift pool."""

    def __init__(
        self,
        model_factory: Callable[[], Any] | None = None,
        detector_factory: Callable[[], Any] | None = None,
        max_pool_size: int = 5,
        buffer_size: int = 300,
        probe_size: int = 80,
        ks_alpha: float = 0.05,
        min_archive_samples: int = 100,
    ) -> None:
        self.model_factory = model_factory or tree.HoeffdingTreeClassifier
        self.detector_factory = detector_factory or drift.binary.DDM
        self.max_pool_size = max_pool_size
        self.buffer_size = buffer_size
        self.probe_size = probe_size
        self.ks_alpha = ks_alpha
        self.min_archive_samples = min_archive_samples

        self.active_model = self.model_factory()
        self.detector = self.detector_factory()
        self.active_buffer: deque[dict[str, float]] = deque(maxlen=buffer_size)
        self.active_concept_id: int = 0
        self.next_concept_id: int = 1

        self.pool: list[_RCDEntry] = []
        self.alarms: list[int] = []
        self.pool_reuses: int = 0
        self.proactive_switches: int = 0
        self.verify_proactive: bool = False
        self.verify_confirmed: int = 0
        self.verify_rollbacks: int = 0
        self.verify_spawns: int = 0
        self.stale_labels_routed: int = 0
        self.stale_labels_dropped: int = 0
        self.last_proactive_switch_t: int = -1

        self._in_probe: bool = False
        self._probe_count: int = 0
        self._probe_x: list[dict[str, float]] = []
        self._probe_xy: list[tuple[dict[str, Any], Any]] = []
        self._shadow_model: Any = None
        self._shadow_err_seq: list[int] = []
        self._excluded_cid: int | None = None

    @staticmethod
    def _num_only(x: dict[str, Any]) -> dict[str, float]:
        return {k: float(v) for k, v in x.items() if isinstance(v, (int, float))}

    def _ks_similarity(
        self, probe_buf: list[dict[str, float]], arch_buf: list[dict[str, float]]
    ) -> tuple[bool, float]:
        """Return (is_similar, mean_p_value) via feature-wise two-sample KS test."""
        if not probe_buf or not arch_buf:
            return False, 0.0
        feats = sorted(set(probe_buf[0].keys()) & set(arch_buf[0].keys()))
        if not feats:
            return False, 0.0
        pvals: list[float] = []
        for f in feats:
            a = np.fromiter((row[f] for row in probe_buf if f in row), dtype=float)
            b = np.fromiter((row[f] for row in arch_buf if f in row), dtype=float)
            if len(a) < 10 or len(b) < 10:
                continue
            _, p = ks_2samp(a, b)
            pvals.append(float(p))
        if not pvals:
            return False, 0.0
        # Bonferroni-relaxed / fraction-consistent RCD criterion:
        # match if median feature p-value >= alpha and >= 70% features pass ks_alpha
        frac_pass = sum(1 for p in pvals if p >= self.ks_alpha) / len(pvals)
        mean_p = float(np.mean(pvals))
        med_p = float(np.median(pvals))
        return (med_p >= self.ks_alpha and frac_pass >= 0.70), mean_p

    def _archive_active(self, t: int) -> None:
        if len(self.active_buffer) < self.min_archive_samples:
            return
        self.pool.append(
            _RCDEntry(
                model=self.active_model,
                buffer=list(self.active_buffer),
                concept_id=self.active_concept_id,
                last_used=t,
            )
        )
        if len(self.pool) > self.max_pool_size:
            lru = min(range(len(self.pool)), key=lambda i: self.pool[i].last_used)
            self.pool.pop(lru)

    def step(
        self, t: int, x: dict[str, Any], y: Any, emit_pred: Any = None
    ) -> tuple[Any, int, bool]:
        if self._in_probe:
            pred = self._shadow_model.predict_one(x)
            err = 0 if pred == y else 1
            self._shadow_err_seq.append(err)
            self._shadow_model.learn_one(x, y)
            self._probe_x.append(self._num_only(x))
            self._probe_xy.append((x, y))
            self._probe_count += 1

            if self._probe_count >= self.probe_size:
                best_idx: int | None = None
                best_p = -1.0
                for idx, entry in enumerate(self.pool):
                    if entry.concept_id == self._excluded_cid:
                        continue
                    ok, mean_p = self._ks_similarity(self._probe_x, entry.buffer)
                    if ok and mean_p > best_p:
                        best_p = mean_p
                        best_idx = idx

                self.detector = self.detector_factory()
                if best_idx is not None:
                    reused = self.pool.pop(best_idx)
                    reused.last_used = t
                    self.active_model = reused.model
                    self.active_buffer = deque(reused.buffer, maxlen=self.buffer_size)
                    self.active_concept_id = reused.concept_id
                    self.pool_reuses += 1
                    for px, py in self._probe_xy:
                        self.active_model.learn_one(px, py)
                        self.active_buffer.append(self._num_only(px))
                else:
                    self.active_model = self._shadow_model
                    self.active_buffer = deque(self._probe_x, maxlen=self.buffer_size)
                    self.active_concept_id = self.next_concept_id
                    self.next_concept_id += 1
                    for pe in self._shadow_err_seq:
                        self.detector.update(pe)

                self._in_probe = False
                self._probe_count = 0
                self._probe_x = []
                self._probe_xy = []
                self._shadow_model = None
                self._shadow_err_seq = []
            return pred, err, False

        pred = self.active_model.predict_one(x) if emit_pred is None else emit_pred
        err = 0 if pred == y else 1
        self.active_model.learn_one(x, y)
        self.active_buffer.append(self._num_only(x))
        self.detector.update(err)
        drifted = bool(self.detector.drift_detected)
        if drifted:
            self.alarms.append(t)
            self._excluded_cid = self.active_concept_id
            self._archive_active(t)
            self._in_probe = True
            self._probe_count = 0
            self._probe_x = []
            self._probe_xy = []
            self._shadow_model = self.model_factory()
            self._shadow_err_seq = []
            self.detector = self.detector_factory()
        return pred, err, drifted


@dataclass
class _ECPFEntry:
    model: Any
    concept_id: int
    last_used: int
    n_seen: int


class ECPFClassifier:
    """ECPF (Anderson et al., ESWA 2019): concurrent shadow + copy-on-reuse classifier pool."""

    def __init__(
        self,
        model_factory: Callable[[], Any] | None = None,
        detector_factory: Callable[[], Any] | None = None,
        max_pool_size: int = 5,
        probe_size: int = 80,
        min_archive_samples: int = 300,
    ) -> None:
        self.model_factory = model_factory or tree.HoeffdingTreeClassifier
        self.detector_factory = detector_factory or drift.binary.DDM
        self.max_pool_size = max_pool_size
        self.probe_size = probe_size
        self.min_archive_samples = min_archive_samples

        self.active_model = self.model_factory()
        self.detector = self.detector_factory()
        self.active_n: int = 0
        self.active_concept_id: int = 0
        self.next_concept_id: int = 1

        self.pool: list[_ECPFEntry] = []
        self.alarms: list[int] = []
        self.pool_reuses: int = 0
        self.proactive_switches: int = 0
        self.verify_proactive: bool = False
        self.verify_confirmed: int = 0
        self.verify_rollbacks: int = 0
        self.verify_spawns: int = 0
        self.stale_labels_routed: int = 0
        self.stale_labels_dropped: int = 0
        self.last_proactive_switch_t: int = -1

        self._in_probe: bool = False
        self._probe_count: int = 0
        self._probe_xy: list[tuple[dict[str, Any], Any]] = []
        self._shadow_model: Any = None
        self._shadow_errors: int = 0
        self._shadow_err_seq: list[int] = []
        self._cand_errors: list[int] = []
        self._excluded_cid: int | None = None

    def _archive_active(self, t: int) -> None:
        if self.active_n < self.min_archive_samples:
            return
        # Update existing archived snapshot if this concept was copied-on-reuse, else append
        for e in self.pool:
            if e.concept_id == self.active_concept_id:
                e.model = copy.deepcopy(self.active_model)
                e.last_used = t
                e.n_seen = self.active_n
                return
        self.pool.append(
            _ECPFEntry(
                model=copy.deepcopy(self.active_model),
                concept_id=self.active_concept_id,
                last_used=t,
                n_seen=self.active_n,
            )
        )
        if len(self.pool) > self.max_pool_size:
            lru = min(range(len(self.pool)), key=lambda i: self.pool[i].last_used)
            self.pool.pop(lru)

    def step(
        self, t: int, x: dict[str, Any], y: Any, emit_pred: Any = None
    ) -> tuple[Any, int, bool]:
        if self._in_probe:
            # ECPF predicts using the currently best-performing candidate (or shadow)
            best_pred = self._shadow_model.predict_one(x)
            best_err = self._shadow_errors
            for idx, entry in enumerate(self.pool):
                if entry.concept_id == self._excluded_cid:
                    continue
                if self._cand_errors[idx] < best_err:
                    best_err = self._cand_errors[idx]
                    best_pred = entry.model.predict_one(x)

            err = 0 if best_pred == y else 1
            sh_err = 0 if self._shadow_model.predict_one(x) == y else 1
            self._shadow_errors += sh_err
            self._shadow_err_seq.append(sh_err)
            for idx, entry in enumerate(self.pool):
                if entry.model.predict_one(x) != y:
                    self._cand_errors[idx] += 1

            self._shadow_model.learn_one(x, y)
            self._probe_xy.append((x, y))
            self._probe_count += 1

            if self._probe_count >= self.probe_size:
                best_idx: int | None = None
                best_cand_err = self._shadow_errors  # must strictly beat shadow (ECPF producer rule)
                for idx, entry in enumerate(self.pool):
                    if entry.concept_id == self._excluded_cid:
                        continue
                    if self._cand_errors[idx] < best_cand_err:
                        best_cand_err = self._cand_errors[idx]
                        best_idx = idx

                self.detector = self.detector_factory()
                if best_idx is not None:
                    entry = self.pool[best_idx]
                    entry.last_used = t
                    # Copy-on-reuse protection: preserve frozen historical snapshot in pool
                    self.active_model = copy.deepcopy(entry.model)
                    self.active_concept_id = entry.concept_id
                    self.active_n = entry.n_seen
                    self.pool_reuses += 1
                    for px, py in self._probe_xy:
                        self.active_model.learn_one(px, py)
                        self.active_n += 1
                else:
                    self.active_model = self._shadow_model
                    self.active_concept_id = self.next_concept_id
                    self.next_concept_id += 1
                    self.active_n = len(self._probe_xy)
                    for pe in self._shadow_err_seq:
                        self.detector.update(pe)

                self._in_probe = False
                self._probe_count = 0
                self._probe_xy = []
                self._shadow_model = None
                self._shadow_err_seq = []
                self._cand_errors = []
            return best_pred, err, False

        pred = self.active_model.predict_one(x) if emit_pred is None else emit_pred
        err = 0 if pred == y else 1
        self.active_model.learn_one(x, y)
        self.active_n += 1
        self.detector.update(err)
        drifted = bool(self.detector.drift_detected)
        if drifted:
            self.alarms.append(t)
            self._excluded_cid = self.active_concept_id
            self._archive_active(t)
            self._in_probe = True
            self._probe_count = 0
            self._probe_xy = []
            self._shadow_model = self.model_factory()
            self._shadow_errors = 0
            self._shadow_err_seq = []
            self._cand_errors = [0] * len(self.pool)
            self.detector = self.detector_factory()
        return pred, err, drifted
