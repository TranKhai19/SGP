"""Automated unit tests verifying all 7 SGP delayed-feedback & bounded-memory invariants.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cep_pool import CEPPoolClassifier, PoolEntry, StatisticalGene


class _ConstModel:
    """Deterministic stub classifier that always predicts a fixed label and counts learns."""

    def __init__(self, pred: int) -> None:
        self.pred = pred
        self.learned: list[tuple[dict[str, Any], Any]] = []

    def predict_one(self, x: dict[str, Any]) -> int:
        return self.pred

    def learn_one(self, x: dict[str, Any], y: Any) -> None:
        self.learned.append((x, y))


class _SpyDetector:
    """Stub drift detector that records every error passed to update()."""

    def __init__(self, trigger_on: int | None = None) -> None:
        self.errors: list[int] = []
        self.trigger_on = trigger_on
        self.drift_detected = False

    def update(self, err: int) -> None:
        self.errors.append(err)
        self.drift_detected = self.trigger_on is not None and len(self.errors) >= self.trigger_on


def _make_mature_entry(cid: int, pred: int, mean_x: float, n: int = 350) -> PoolEntry:
    model = _ConstModel(pred)
    gene = StatisticalGene(True, True)
    for _ in range(n):
        gene.update({"f0": mean_x}, pred)
    return PoolEntry(model=model, gene=gene, concept_id=cid, created_at=1, last_used=1, usage_count=1)


class TestSGPInvariants(unittest.TestCase):
    def test_invariant1_no_label_leakage_in_observe_and_predict(self) -> None:
        sgp = CEPPoolClassifier(model_factory=lambda: _ConstModel(0), detector_factory=_SpyDetector)
        for t in range(1, 60):
            pred, _, cid = sgp.observe_and_predict(t, {"f0": float(t)})
            self.assertEqual(pred, 0)
            self.assertEqual(cid, 0)
        # No labels were provided -> active model learned 0 samples and class_counts is empty
        self.assertEqual(len(sgp.active_model.learned), 0)
        self.assertEqual(sgp.active_gene.total_n, 0)
        self.assertEqual(len(sgp.active_gene.class_counts), 0)

    def test_invariant2_stale_label_routing_and_eviction_drop(self) -> None:
        sgp = CEPPoolClassifier(model_factory=lambda: _ConstModel(1), detector_factory=_SpyDetector, verify_size=10)
        prev_entry = _make_mature_entry(cid=0, pred=0, mean_x=0.0)
        cand_entry = _make_mature_entry(cid=1, pred=1, mean_x=5.0)
        archived_entry = _make_mature_entry(cid=2, pred=2, mean_x=-5.0)

        # Simulate tentative proactive switch at t=100 from cid=0 -> cid=1
        sgp.pool = [archived_entry]
        sgp.active_model = cand_entry.model
        sgp.active_gene = cand_entry.gene
        sgp.active_concept_id = 1
        sgp.last_proactive_switch_t = 100
        sgp.last_switch_t = 100
        sgp._in_verify = True
        sgp._verify_count = 0
        sgp._verify_buffer = []
        sgp._verify_gene = StatisticalGene()
        sgp._tent_prev_entry = prev_entry
        sgp._tent_cand_entry = cand_entry
        sgp._tent_shadow_model = _ConstModel(3)
        sgp._tent_cand_errors = 0
        sgp._tent_prev_errors = 0
        sgp._tent_shadow_errors = 0
        sgp._tent_shadow_err_seq = []

        # (a) Stale label from frozen prev (cid=0, emit_t=90 < 100) during in_verify -> DROPPED so
        # pre-switch trap-transition labels [t_trap, t_sw) cannot contaminate frozen h_prev!
        drifted = sgp.update_delayed_label(110, emit_t=90, x={"f0": 0.1}, y=0, emit_cid=0, emit_pred=0)
        self.assertFalse(drifted)
        self.assertEqual(len(prev_entry.model.learned), 0)
        self.assertEqual(len(cand_entry.model.learned), 0)
        self.assertEqual(sgp._verify_count, 0)
        self.assertEqual(sgp.stale_labels_routed, 0)
        self.assertEqual(sgp.stale_labels_dropped, 1)

        # (b) Stale label from archived concept (cid=2, emit_t=85 < 100) -> routed ONLY to archived_entry
        drifted = sgp.update_delayed_label(111, emit_t=85, x={"f0": -5.0}, y=2, emit_cid=2, emit_pred=2)
        self.assertFalse(drifted)
        self.assertEqual(len(archived_entry.model.learned), 1)
        self.assertEqual(sgp._verify_count, 0)
        self.assertEqual(sgp.stale_labels_routed, 1)

        # (c) Stale label from EVICTED concept (cid=99, emit_t=50 < 100) -> DROPPED, NEVER enters verify!
        drifted = sgp.update_delayed_label(112, emit_t=50, x={"f0": 9.9}, y=1, emit_cid=99, emit_pred=1)
        self.assertFalse(drifted)
        self.assertEqual(sgp._verify_count, 0)
        self.assertEqual(len(cand_entry.model.learned), 0)
        self.assertEqual(len(sgp._tent_shadow_model.learned), 0)
        self.assertEqual(sgp.stale_labels_dropped, 2)

        # (d) Stale label emitted by transient shadow (cid=-1, emit_t=95 < 100) -> DROPPED safely
        sgp.update_delayed_label(113, emit_t=95, x={"f0": 1.0}, y=0, emit_cid=-1, emit_pred=0)
        self.assertEqual(sgp._verify_count, 0)
        self.assertEqual(sgp.stale_labels_dropped, 3)

        # (e) Post-verify arrival of a transient shadow label (emit_cid=-1) when active model is NOT from shadow:
        # trains active model on post-switch sample without polluting active detector with shadow's e_emit!
        sgp._in_verify = False
        sgp._active_from_shadow = False
        spy_det_before = len(sgp.detector.errors)
        sgp.update_delayed_label(150, emit_t=120, x={"f0": 1.0}, y=0, emit_cid=-1, emit_pred=1)
        self.assertEqual(len(cand_entry.model.learned), 1)
        self.assertEqual(len(sgp.detector.errors), spy_det_before)

        # (f) Supervised-switch stale label outside verification (emit_t < last_switch_t, emit_cid != active)
        sgp.last_proactive_switch_t = -1
        sgp.last_switch_t = 200
        sgp.active_concept_id = 1
        sgp.update_delayed_label(210, emit_t=150, x={"f0": 9.9}, y=0, emit_cid=77, emit_pred=0)
        self.assertEqual(len(cand_entry.model.learned), 1)
        self.assertEqual(sgp.stale_labels_dropped, 4)

        # (g) Stale label from an older concept arriving while in_probe=True MUST NOT leak into probing
        sgp._in_probe = True
        sgp._probe_count = 0
        sgp._probe_buffer = []
        sgp._probe_gene = StatisticalGene()
        sgp._shadow_model = _ConstModel(0)
        sgp._shadow_errors = 0
        sgp._shadow_err_seq = []
        sgp._pool_probe_errors = [0] * len(sgp.pool)
        sgp._pool_n10 = [0] * len(sgp.pool)
        sgp._pool_n01 = [0] * len(sgp.pool)
        sgp.update_delayed_label(215, emit_t=150, x={"f0": 9.9}, y=0, emit_cid=77, emit_pred=0)
        self.assertEqual(sgp._probe_count, 0)
        self.assertEqual(len(sgp._shadow_model.learned), 0)
        self.assertEqual(sgp.stale_labels_dropped, 5)

    def test_invariant3_prediction_provenance_in_verify_and_probe(self) -> None:
        sgp = CEPPoolClassifier(model_factory=lambda: _ConstModel(1), detector_factory=_SpyDetector)
        prev_entry = _make_mature_entry(cid=10, pred=0, mean_x=0.0)
        cand_entry = _make_mature_entry(cid=20, pred=1, mean_x=5.0)
        sgp.active_model = cand_entry.model
        sgp.active_concept_id = 20
        sgp._in_verify = True
        sgp._verify_count = 20
        sgp._tent_prev_entry = prev_entry
        sgp._tent_cand_entry = cand_entry
        sgp._tent_shadow_model = _ConstModel(2)

        # Case A: prev has fewest errors -> must return pred=0, cid=10
        sgp._tent_cand_errors, sgp._tent_prev_errors, sgp._tent_shadow_errors = 15, 2, 10
        pred, _, cid = sgp.observe_and_predict(100, {"f0": 0.0})
        self.assertEqual((pred, cid), (0, 10))

        # Case B: shadow has fewest errors -> must return pred=2, cid=-1
        sgp._tent_cand_errors, sgp._tent_prev_errors, sgp._tent_shadow_errors = 15, 12, 1
        pred, _, cid = sgp.observe_and_predict(101, {"f0": 0.0})
        self.assertEqual((pred, cid), (2, -1))

        # Case C: cand has fewest errors -> must return pred=1, cid=20
        sgp._tent_cand_errors, sgp._tent_prev_errors, sgp._tent_shadow_errors = 1, 12, 10
        pred, _, cid = sgp.observe_and_predict(102, {"f0": 0.0})
        self.assertEqual((pred, cid), (1, 20))

        # Probe mode provenance
        sgp._in_verify = False
        sgp._in_probe = True
        sgp._excluded_concept_id = 10
        sgp._shadow_model = _ConstModel(9)
        sgp._shadow_errors = 10
        sgp.pool = [_make_mature_entry(cid=30, pred=3, mean_x=1.0)]
        sgp._pool_probe_errors = [2]
        pred, _, cid = sgp.observe_and_predict(103, {"f0": 1.0})
        self.assertEqual((pred, cid), (3, 30))

        sgp._shadow_errors = 0
        pred, _, cid = sgp.observe_and_predict(104, {"f0": 1.0})
        self.assertEqual((pred, cid), (9, -1))

    def test_invariant4_and_6_blocked_candidate_persists_and_frozen_models_uncorrupted(self) -> None:
        sgp = CEPPoolClassifier(model_factory=lambda: _ConstModel(2), detector_factory=_SpyDetector, verify_size=10)
        prev_entry = _make_mature_entry(cid=0, pred=0, mean_x=0.0, n=350)
        cand_entry = _make_mature_entry(cid=1, pred=1, mean_x=5.0, n=350)
        sgp.active_model = cand_entry.model
        sgp.active_gene = cand_entry.gene
        sgp.active_concept_id = 1
        sgp._in_verify = True
        sgp._verify_count = 0
        sgp._verify_buffer = []
        sgp._verify_gene = StatisticalGene()
        sgp._tent_prev_entry = prev_entry
        sgp._tent_cand_entry = cand_entry
        sgp._tent_shadow_model = _ConstModel(2)  # shadow predicts true label 2!
        sgp._tent_cand_errors = 0
        sgp._tent_prev_errors = 0
        sgp._tent_shadow_errors = 0
        sgp._tent_shadow_err_seq = []
        sgp.last_proactive_switch_t = 500
        sgp.last_switch_t = 500

        # Feed 10 post-switch verification labels with y=2 (TRAP: both cand=1 and prev=0 are 100% wrong!)
        for k in range(10):
            sgp.update_delayed_label(600 + k, emit_t=500 + k, x={"f0": 5.0}, y=2, emit_cid=1, emit_pred=1)

        # Must have executed Case 3: REJECT & SPAWN
        self.assertFalse(sgp._in_verify)
        self.assertEqual(sgp.verify_spawns, 1)
        # Invariant 4: cand_entry (cid=1) MUST remain blocked in _pro_blocked_cids!
        self.assertIn(1, sgp._pro_blocked_cids)
        # Invariant 6: BOTH cand_entry and prev_entry returned to pool 100% UNCORRUPTED!
        self.assertEqual(cand_entry.gene.total_n, 350)
        self.assertEqual(len(cand_entry.model.learned), 0)
        self.assertEqual(prev_entry.gene.total_n, 350)
        self.assertEqual(len(prev_entry.model.learned), 0)
        self.assertEqual({e.concept_id for e in sgp.pool}, {0, 1})

    def test_invariant5_detector_receives_original_e_emit_not_e_arrival(self) -> None:
        spy_det = _SpyDetector()
        # Active model at arrival predicts 0, so e_arrival for y=1 would be 1, while e_emit for emit_pred=1 is 0!
        sgp = CEPPoolClassifier(model_factory=lambda: _ConstModel(0), detector_factory=lambda: spy_det)
        sgp.update_delayed_label(t_now=210, emit_t=10, x={"f0": 1.0}, y=1, emit_cid=0, emit_pred=1)
        # Also test opposite: active model predicts 0 (matches y=0), while emit_pred was 1 -> e_emit=1, e_arrival=0
        sgp.update_delayed_label(t_now=211, emit_t=11, x={"f0": 1.0}, y=0, emit_cid=0, emit_pred=1)
        self.assertEqual(spy_det.errors, [0, 1])

    def test_invariant7_strictly_bounded_internal_structures(self) -> None:
        sgp = CEPPoolClassifier(
            model_factory=lambda: _ConstModel(0),
            detector_factory=_SpyDetector,
            max_pool_size=3,
            max_alarm_history=5,
        )
        # Must NOT have unbounded _self_dist_by_cid dict
        self.assertFalse(hasattr(sgp, "_self_dist_by_cid"))

        # Insert 25 distinct concepts & 20 alarms -> all internal structures stay strictly bounded
        for cid in range(1, 26):
            sgp.alarms.append(cid * 100)
            entry = _make_mature_entry(cid=cid, pred=cid % 2, mean_x=float(cid))
            entry.last_used = cid * 100
            sgp._pro_blocked_cids.add(cid)
            sgp._insert_pool_entry(entry)

        self.assertLessEqual(len(sgp.pool), 3)
        self.assertLessEqual(len(sgp._pro_blocked_cids), 3)
        self.assertLessEqual(len(sgp.alarms), 5)
        self.assertEqual(sgp.evictions, 22)

    def test_invariant8_mcnemar_gate_rejects_statistically_insignificant_margin(self) -> None:
        # Candidate beats shadow by only 2 samples (n10=6, n01=4 -> z = 2/sqrt(10)=0.63 < 1.64) -> MUST REJECT!
        sgp = CEPPoolClassifier(
            model_factory=lambda: _ConstModel(0),
            detector_factory=_SpyDetector,
            probe_size=10,
            use_mcnemar_gate=True,
            mcnemar_z=1.64,
        )
        cand_entry = _make_mature_entry(cid=1, pred=1, mean_x=0.0, n=350)
        sgp.pool = [cand_entry]
        sgp._in_probe = True
        sgp._excluded_concept_id = 0
        sgp._probe_gene = cand_entry.gene
        sgp._shadow_model = _ConstModel(0)
        sgp._shadow_errors = 6
        sgp._shadow_err_seq = [1] * 6 + [0] * 4
        sgp._pool_probe_errors = [4]  # 4 <= 0.95 * 6 passes raw ratio, but fails McNemar!
        sgp._pool_n10 = [6]
        sgp._pool_n01 = [4]
        sgp._probe_buffer = [({"f0": 0.0}, 1)] * 10
        sgp._finalize_probe(100)
        self.assertEqual(sgp.pool_reuses, 0)

        # Now candidate clearly beats shadow (n10=9, n01=1 -> z = 8/sqrt(10)=2.53 >= 1.64) -> MUST ACCEPT!
        sgp2 = CEPPoolClassifier(
            model_factory=lambda: _ConstModel(0),
            detector_factory=_SpyDetector,
            probe_size=10,
            use_mcnemar_gate=True,
            mcnemar_z=1.64,
        )
        cand2 = _make_mature_entry(cid=1, pred=1, mean_x=0.0, n=350)
        sgp2.pool = [cand2]
        sgp2._in_probe = True
        sgp2._excluded_concept_id = 0
        sgp2._probe_gene = cand2.gene
        sgp2._shadow_model = _ConstModel(0)
        sgp2._shadow_errors = 9
        sgp2._shadow_err_seq = [1] * 9 + [0]
        sgp2._pool_probe_errors = [1]
        sgp2._pool_n10 = [9]
        sgp2._pool_n01 = [1]
        sgp2._probe_buffer = [({"f0": 0.0}, 1)] * 10
        sgp2._finalize_probe(100)
        self.assertEqual(sgp2.pool_reuses, 1)
        self.assertEqual(sgp2.active_concept_id, 1)

        # Exact small-sample binomial & Yates edge cases (Reviewer Major Issue C)
        self.assertFalse(CEPPoolClassifier._mcnemar_significant(0, 0))
        self.assertFalse(CEPPoolClassifier._mcnemar_significant(3, 0))  # p = 0.125 > 0.05
        self.assertFalse(CEPPoolClassifier._mcnemar_significant(4, 0))  # p = 0.0625 > 0.05
        self.assertTrue(CEPPoolClassifier._mcnemar_significant(5, 0))   # p = 0.03125 <= 0.05
        self.assertTrue(CEPPoolClassifier._mcnemar_significant(15, 5))  # n=20 Yates pass
        self.assertFalse(CEPPoolClassifier._mcnemar_significant(13, 7)) # n=20 Yates fail


if __name__ == "__main__":
    unittest.main()
