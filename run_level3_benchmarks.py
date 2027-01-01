"""Single-Thesis Live Kafka Benchmark Suite (Reliable Reactivation under Delayed Feedback):

Runs over live Apache Kafka (localhost:9092) without tracemalloc distortion during timing:
  1. results/don1_delay_rbf.csv            : 5-seed RBF_Reocc (15-feat, 4-class, 6 cycles, d in {0, 50, 200, 500})
                                             with Oracle, DDM, ADWIN, ErrorPool, CentroidPool, SGP-NoProact,
                                             SGP-NoVerify, SGP (Verified), SGP-ADWIN + direct reactivation metrics.
  2. results/stage3_trap_virtual_nonrec.csv: 5-seed adversarial & boundary benchmarks over live Kafka:
                                             - RBF_Trap (P(X) recurs w/ FLIPPED P(Y|X), d=0,200,500)
                                             - RBF_Virtual (pure virtual drift, d=0,200,500)
                                             - Agrawal_NonRec (strictly non-recurring 0->2->4->6, d=0,200)
                                             - Sine_Reocc (pure real drift negative control, d=0,200,500)
  3. results/don2_detector_agnostic.csv    : Real-world INSECTS + Elec2 (d=0) and Ins_Reocc_Bal (d=200)
                                             comparing DDM, ADWIN, ErrorPool, CentroidPool, SGP-NoProact,
                                             SGP-NoVerify, SGP, SGP-ADWIN-NoVerify, SGP-ADWIN.
  4. results/don3_memory_profile.csv       : Clean tracemalloc peak memory (KB) for M_total (pool+gene+probe+pending).
"""

from __future__ import annotations

import csv
import json
import math
import time
import tracemalloc
import uuid
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
from confluent_kafka import Consumer, Producer
from river import drift, tree

import metrics
import producer as prod_mod
from baselines_recurring import ECPFClassifier, RCDClassifier
from cep_pool import CEPPoolClassifier, CentroidPoolClassifier, ErrorPoolClassifier

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
BOOTSTRAP = "localhost:9092"


def _iter_dataset(dataset: str, seed: int):
    if dataset in prod_mod.INSECTS_DEFAULT_DRIFTS or dataset == "Elec2":
        dps = prod_mod.INSECTS_DEFAULT_DRIFTS.get(dataset, [])
        return prod_mod._iter_river_real_stream(dataset, dps, max_samples=None), dps
    if dataset in ("RBF_Reocc", "RBF_Virtual"):
        dps = [3000, 6000, 9000, 12000, 15000]
        return prod_mod._iter_synthetic_stream(dataset, 18000, seed, dps), dps
    if dataset in ("RBF_Trap", "RBF_Trap_Partial", "Agrawal_NonRec"):
        dps = [3000, 6000, 9000]
        return prod_mod._iter_synthetic_stream(dataset, 12000, seed, dps), dps
    if dataset == "RBF_Trap_Evicted":
        dps = [3000, 6000, 9000, 12000]
        return prod_mod._iter_synthetic_stream(dataset, 15000, seed, dps), dps
    dps = [3000, 7000]
    return prod_mod._iter_synthetic_stream(dataset, 10000, seed, dps), dps


def _recurring_drifts(dataset: str, dps: list[int]) -> list[int]:
    if dataset == "RBF_Reocc":
        return [9000, 12000, 15000]
    if dataset in ("RBF_Trap", "RBF_Trap_Partial"):
        return [6000]
    if dataset == "RBF_Trap_Evicted":
        return [12000]
    if dataset == "Sine_Reocc":
        return [7000]
    if dataset == "Ins_Reocc_Bal":
        return [53364]
    return []


def _stream_to_kafka(topic: str, dataset: str, seed: int, delay: int) -> list[int]:
    stream, dps = _iter_dataset(dataset, seed)
    p = Producer({"bootstrap.servers": BOOTSTRAP, "linger.ms": 2})
    p.produce(
        topic,
        value=json.dumps({"event": "start", "dataset": dataset, "seed": seed, "delay": delay, "dps": dps}).encode("utf-8"),
    )
    p.flush()
    sent = 0
    for t, x, y, is_drift, concept in stream:
        p.produce(
            topic,
            value=json.dumps({"event": "data", "t": t, "x": x, "y": y, "is_drift": is_drift, "concept": int(concept)}).encode("utf-8"),
        )
        sent = t
        if t % 1000 == 0:
            p.poll(0)
    p.produce(topic, value=json.dumps({"event": "end", "total": sent}).encode("utf-8"))
    p.flush()
    return dps


class _ReactTracker:
    """Offline concept-ID instrumentation (zero leakage into algorithm)."""

    def __init__(self, obj: CEPPoolClassifier) -> None:
        self.obj = obj
        self.cid_counts: dict[int, Counter] = {0: Counter()}
        self.events: list[dict[str, Any]] = []
        self._last_reuses = 0
        self._last_pro = 0

    def record_label(self, cid: int, true_c: int) -> None:
        c = self.cid_counts.get(cid)
        if c is None:
            c = Counter()
            self.cid_counts[cid] = c
        c[true_c] += 1

    def owner(self, cid: int) -> int | None:
        c = self.cid_counts.get(cid)
        return c.most_common(1)[0][0] if c else None

    def check(self, t: int, true_c: int) -> None:
        # Log tentative proactive trigger immediately when proactive_switches increments
        if self.obj.proactive_switches > self._last_pro:
            cid = self.obj.active_concept_id
            own = self.owner(cid)
            self.events.append({"t": t, "type": "proactive", "cid": cid, "correct": (own == true_c)})
            self._last_pro = self.obj.proactive_switches
            # If unverified, pool_reuses incremented simultaneously; sync to avoid double-counting
            if not self.obj.verify_proactive:
                self._last_reuses = self.obj.pool_reuses
        elif self.obj.pool_reuses > self._last_reuses:
            # Skip verification-confirm reuses (already logged at proactive trigger time)
            if self.obj.verify_confirmed > sum(1 for e in self.events if e.get("vconf")):
                self.events.append({"t": t, "type": "vconf", "cid": self.obj.active_concept_id, "correct": True, "vconf": True})
            else:
                cid = self.obj.active_concept_id
                own = self.owner(cid)
                self.events.append({"t": t, "type": "supervised", "cid": cid, "correct": (own == true_c)})
            self._last_reuses = self.obj.pool_reuses


def run_kafka_multi(dataset: str, seed: int, delay: int, methods: list[str]) -> list[dict[str, Any]]:
    """Stream dataset once through live Kafka and evaluate all methods in parallel."""
    uid = uuid.uuid4().hex[:8]
    topic = f"sgp3-{dataset.lower()}-s{seed}-d{delay}-{uid}"
    group_id = f"grp-sgp3-{uid}"

    dps = _stream_to_kafka(topic, dataset, seed, delay)

    c = Consumer(
        {
            "bootstrap.servers": BOOTSTRAP,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    c.subscribe([topic])

    max_pending = max(delay + 16, 1000)
    runners: dict[str, dict[str, Any]] = {}
    for m in methods:
        if m == "Oracle":
            runners[m] = {"kind": "oracle", "models": {}, "q": deque(maxlen=max_pending)}
        elif m == "DDM":
            runners[m] = {"kind": "base", "clf": tree.HoeffdingTreeClassifier(), "det_fn": drift.binary.DDM, "det": drift.binary.DDM(), "alarms": [], "cd": 0, "cd_len": 0, "q": deque(maxlen=max_pending)}
        elif m == "DDM+CD80":
            runners[m] = {"kind": "base", "clf": tree.HoeffdingTreeClassifier(), "det_fn": drift.binary.DDM, "det": drift.binary.DDM(), "alarms": [], "cd": 0, "cd_len": 80, "q": deque(maxlen=max_pending)}
        elif m == "ADWIN":
            fn = lambda: drift.ADWIN(delta=0.002)
            runners[m] = {"kind": "base", "clf": tree.HoeffdingTreeClassifier(), "det_fn": fn, "det": fn(), "alarms": [], "cd": 0, "cd_len": 0, "q": deque(maxlen=max_pending)}
        elif m == "ADWIN+CD80":
            fn = lambda: drift.ADWIN(delta=0.002)
            runners[m] = {"kind": "base", "clf": tree.HoeffdingTreeClassifier(), "det_fn": fn, "det": fn(), "alarms": [], "cd": 0, "cd_len": 80, "q": deque(maxlen=max_pending)}
        elif m == "RCD":
            obj = RCDClassifier(detector_factory=drift.binary.DDM)
            runners[m] = {"kind": "pool", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "ECPF":
            obj = ECPFClassifier(detector_factory=drift.binary.DDM)
            runners[m] = {"kind": "pool", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "ErrorPool":
            obj = ErrorPoolClassifier(detector_factory=drift.binary.DDM)
            runners[m] = {"kind": "pool", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "CentroidPool":
            obj = CentroidPoolClassifier(detector_factory=drift.binary.DDM)
            runners[m] = {"kind": "pool", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP-NoProact":
            obj = CEPPoolClassifier(detector_factory=drift.binary.DDM, proactive_enabled=False, verify_proactive=False)
            runners[m] = {"kind": "pool", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP-NoVerify":
            obj = CEPPoolClassifier(detector_factory=drift.binary.DDM, proactive_enabled=True, verify_proactive=False)
            runners[m] = {"kind": "sgp", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP":
            obj = CEPPoolClassifier(detector_factory=drift.binary.DDM, proactive_enabled=True, verify_proactive=True)
            runners[m] = {"kind": "sgp", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP-K2":
            obj = CEPPoolClassifier(detector_factory=drift.binary.DDM, max_pool_size=2, proactive_enabled=True, verify_proactive=True)
            runners[m] = {"kind": "sgp", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP-K2-NoVerify":
            obj = CEPPoolClassifier(detector_factory=drift.binary.DDM, max_pool_size=2, proactive_enabled=True, verify_proactive=False)
            runners[m] = {"kind": "sgp", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP-ADWIN-NoVerify":
            fn = lambda: drift.ADWIN(delta=0.002)
            obj = CEPPoolClassifier(detector_factory=fn, proactive_enabled=True, verify_proactive=False)
            runners[m] = {"kind": "sgp", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        elif m == "SGP-ADWIN":
            fn = lambda: drift.ADWIN(delta=0.002)
            obj = CEPPoolClassifier(detector_factory=fn, proactive_enabled=True, verify_proactive=True)
            runners[m] = {"kind": "sgp", "obj": obj, "trk": _ReactTracker(obj), "q": deque(maxlen=max_pending)}
        else:
            raise ValueError(f"Unknown method: {m}")

    errs: dict[str, list[int]] = {m: [] for m in methods}
    tsec: dict[str, float] = {m: 0.0 for m in methods}
    idle = time.monotonic()

    try:
        while True:
            msg = c.poll(0.5)
            if msg is None:
                if time.monotonic() - idle > 15.0:
                    break
                continue
            if msg.error():
                continue
            idle = time.monotonic()
            data = json.loads(msg.value().decode("utf-8"))
            ev = data.get("event")
            if ev == "start":
                continue
            if ev == "end":
                break
            t, x, y, true_c = int(data["t"]), data["x"], data["y"], int(data.get("concept", 0))

            for m, st in runners.items():
                t0 = time.perf_counter()
                kind = st["kind"]
                if kind == "oracle":
                    mdls = st["models"]
                    if true_c not in mdls:
                        mdls[true_c] = tree.HoeffdingTreeClassifier()
                    errs[m].append(0 if mdls[true_c].predict_one(x) == y else 1)
                    if delay <= 0:
                        mdls[true_c].learn_one(x, y)
                    else:
                        st["q"].append((x, y, true_c))
                        if len(st["q"]) > delay:
                            dx, dy, dc = st["q"].popleft()
                            mdls[dc].learn_one(dx, dy)
                elif kind == "base":
                    e = 0 if st["clf"].predict_one(x) == y else 1
                    errs[m].append(e)
                    if delay <= 0:
                        st["clf"].learn_one(x, y)
                        if st["cd"] > 0:
                            st["cd"] -= 1
                        else:
                            st["det"].update(e)
                            if st["det"].drift_detected:
                                st["alarms"].append(t)
                                st["clf"] = tree.HoeffdingTreeClassifier()
                                st["det"] = st["det_fn"]()
                                st["cd"] = st["cd_len"]
                    else:
                        st["q"].append((t, x, y, e))
                        if len(st["q"]) > delay:
                            _, dx, dy, de = st["q"].popleft()
                            st["clf"].learn_one(dx, dy)
                            if st["cd"] > 0:
                                st["cd"] -= 1
                            else:
                                st["det"].update(de)
                                if st["det"].drift_detected:
                                    st["alarms"].append(t)
                                    st["clf"] = tree.HoeffdingTreeClassifier()
                                    st["det"] = st["det_fn"]()
                                    st["cd"] = st["cd_len"]
                elif kind == "pool":
                    obj, trk = st["obj"], st["trk"]
                    if delay <= 0:
                        _, e, _ = obj.step(t, x, y)
                        errs[m].append(e)
                        if not obj._in_probe:
                            trk.record_label(obj.active_concept_id, true_c)
                        trk.check(t, true_c)
                    else:
                        yp = obj.active_model.predict_one(x)
                        errs[m].append(0 if yp == y else 1)
                        st["q"].append((t, x, y, yp, true_c))
                        if len(st["q"]) > delay:
                            _, dx, dy, ep, dc = st["q"].popleft()
                            obj.step(t, dx, dy, emit_pred=ep)
                            if not obj._in_probe:
                                trk.record_label(obj.active_concept_id, dc)
                            trk.check(t, true_c)
                else:
                    obj, trk = st["obj"], st["trk"]
                    if delay <= 0:
                        _, e, _ = obj.step(t, x, y)
                        errs[m].append(e)
                        if not obj._in_probe:
                            trk.record_label(obj.active_concept_id, true_c)
                        trk.check(t, true_c)
                    else:
                        yp, _, cid = obj.observe_and_predict(t, x)
                        errs[m].append(0 if yp == y else 1)
                        trk.check(t, true_c)
                        st["q"].append((t, x, y, yp, cid, true_c))
                        if len(st["q"]) > delay:
                            et, dx, dy, ep, ecid, dc = st["q"].popleft()
                            obj.update_delayed_label(t, et, dx, dy, ecid, emit_pred=ep)
                            if et < obj.last_proactive_switch_t:
                                trk.record_label(ecid, dc)
                            elif not obj._in_probe and not obj._in_verify:
                                trk.record_label(obj.active_concept_id, dc)
                            trk.check(t, true_c)
                tsec[m] += time.perf_counter() - t0
    finally:
        c.close()

    n = len(errs[methods[0]])
    rec_dps = _recurring_drifts(dataset, dps)
    rows: list[dict[str, Any]] = []
    for m in methods:
        st = runners[m]
        kind = st["kind"]
        alarms = [] if kind == "oracle" else (st["alarms"] if kind == "base" else st["obj"].alarms)
        reuses = 0 if kind in ("oracle", "base") else st["obj"].pool_reuses
        psize = 0 if kind in ("oracle", "base") else len(st["obj"].pool)
        pro_sw = 0 if kind != "sgp" else st["obj"].proactive_switches
        v_conf = 0 if kind != "sgp" else st["obj"].verify_confirmed
        v_roll = 0 if kind != "sgp" else st["obj"].verify_rollbacks
        v_spwn = 0 if kind != "sgp" else st["obj"].verify_spawns

        ev = metrics.evaluate_alarms(dps, alarms) if (dps and kind != "oracle") else {"M1": 0.0, "TDR": 0.0, "FAR": 0.0, "MTD_norm": 0.0, "false": len(alarms)}
        acc = 1.0 - float(np.mean(errs[m]))
        post = 1.0 - float(np.mean([errs[m][i] for dp in dps for i in range(dp - 1, min(dp - 1 + 500, n))])) if dps else acc
        rpost = 1.0 - float(np.mean([errs[m][i] for dp in rec_dps for i in range(dp - 1, min(dp - 1 + 500, n))])) if rec_dps else float("nan")
        dw_acc = 1.0 - float(np.mean([errs[m][i] for dp in rec_dps for i in range(dp - 1, min(dp - 1 + delay, n))])) if (delay > 0 and rec_dps) else float("nan")
        trap_500 = (
            1.0 - float(np.mean(errs[m][8999:9499]))
            if dataset in ("RBF_Trap", "RBF_Trap_Partial")
            else (1.0 - float(np.mean(errs[m][11999:12499])) if dataset == "RBF_Trap_Evicted" else float("nan"))
        )
        trap_1000 = (
            1.0 - float(np.mean(errs[m][8999:9999]))
            if dataset in ("RBF_Trap", "RBF_Trap_Partial")
            else (1.0 - float(np.mean(errs[m][11999:12999])) if dataset == "RBF_Trap_Evicted" else float("nan"))
        )
        rec_1000 = 1.0 - float(np.mean(errs[m][53363:54363])) if dataset == "Ins_Reocc_Bal" else float("nan")

        # Direct reactivation precision / recall / lead time
        react_evs = [e for e in st["trk"].events if e["type"] in ("supervised", "proactive")] if "trk" in st else []
        tp = sum(1 for e in react_evs if e["correct"])
        fp = sum(1 for e in react_evs if not e["correct"])
        pro_evs = [e for e in react_evs if e["type"] == "proactive"]
        pro_tp = sum(1 for e in pro_evs if e["correct"])
        pro_fp = sum(1 for e in pro_evs if not e["correct"])
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")

        recalled, pre_lab = 0, 0
        leads: list[int] = []
        for dp in rec_dps:
            matched = [e for e in react_evs if e["correct"] and dp <= e["t"] <= dp + 1000]
            if matched:
                recalled += 1
                if delay > 0 and matched[0]["t"] < dp + delay:
                    pre_lab += 1
                    leads.append((dp + delay) - matched[0]["t"])
        rec_rate = recalled / len(rec_dps) if rec_dps else float("nan")

        def _r(v: float, nd: int = 4):
            return "" if (isinstance(v, float) and math.isnan(v)) else round(v, nd)

        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "delay": delay,
                "method": m,
                "M1": round(ev["M1"], 4),
                "TDR": round(ev["TDR"], 4),
                "FAR": round(ev["FAR"], 4),
                "MTD_norm": round(ev["MTD_norm"], 4),
                "false_alarms": int(ev["false"]),
                "accuracy": round(acc, 4),
                "post_drift_acc": round(post, 4),
                "rec_post_acc": _r(rpost),
                "delay_win_acc": _r(dw_acc),
                "trap_500_acc": _r(trap_500),
                "trap_1000_acc": _r(trap_1000),
                "rec_1000_acc": _r(rec_1000),
                "pool_reuses": int(reuses),
                "pool_size": int(psize),
                "react_tp": int(tp),
                "react_fp": int(fp),
                "react_prec": _r(prec),
                "react_rec": _r(rec_rate),
                "proactive_switches": int(pro_sw),
                "pro_tp": int(pro_tp),
                "pro_fp": int(pro_fp),
                "pre_label_tp": int(pre_lab),
                "mean_lead": round(float(np.mean(leads)), 1) if leads else 0.0,
                "verify_conf": int(v_conf),
                "verify_roll": int(v_roll),
                "verify_spwn": int(v_spwn),
                "stale_routed": 0 if kind != "sgp" else int(st["obj"].stale_labels_routed),
                "stale_dropped": 0 if kind != "sgp" else int(st["obj"].stale_labels_dropped),
                "avg_latency_us": round((tsec[m] / n) * 1e6, 2),
            }
        )
    return rows


def run_memory_profile() -> list[dict[str, Any]]:
    """Separate clean tracemalloc peak memory measurement (KB) including d=200 pending queue."""
    rows: list[dict[str, Any]] = []
    for ds, delay in (("Sine_Reocc", 0), ("RBF_Reocc", 0), ("RBF_Reocc", 200), ("Ins_Reocc_Bal", 0), ("Ins_Reocc_Bal", 200)):
        stream, _ = _iter_dataset(ds, 42)
        data = list(stream)
        for m in ("DDM", "RCD", "ECPF", "ErrorPool", "CentroidPool", "SGP"):
            tracemalloc.start()
            q = deque(maxlen=max(delay + 16, 1000))
            if m == "DDM":
                clf, det = tree.HoeffdingTreeClassifier(), drift.binary.DDM()
                for t, x, y, _, _ in data:
                    e = 0 if clf.predict_one(x) == y else 1
                    if delay == 0:
                        clf.learn_one(x, y)
                        det.update(e)
                    else:
                        q.append((x, y, e))
                        if len(q) > delay:
                            dx, dy, de = q.popleft()
                            clf.learn_one(dx, dy)
                            det.update(de)
                    if det.drift_detected:
                        clf, det = tree.HoeffdingTreeClassifier(), drift.binary.DDM()
            else:
                if m == "RCD":
                    obj = RCDClassifier()
                elif m == "ECPF":
                    obj = ECPFClassifier()
                elif m == "ErrorPool":
                    obj = ErrorPoolClassifier(max_alarm_history=256)
                elif m == "CentroidPool":
                    obj = CentroidPoolClassifier(max_alarm_history=256)
                else:
                    obj = CEPPoolClassifier(max_alarm_history=256)
                for t, x, y, _, _ in data:
                    if delay == 0:
                        obj.step(t, x, y)
                    elif m == "SGP":
                        yp, _, cid = obj.observe_and_predict(t, x)
                        q.append((t, x, y, yp, cid))
                        if len(q) > delay:
                            et, dx, dy, ep, ecid = q.popleft()
                            obj.update_delayed_label(t, et, dx, dy, ecid, emit_pred=ep)
                    else:
                        yp = obj.active_model.predict_one(x)
                        q.append((t, x, y, yp))
                        if len(q) > delay:
                            _, dx, dy, ep = q.popleft()
                            obj.step(t, dx, dy, emit_pred=ep)
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append({"dataset": ds, "delay": delay, "samples": len(data), "method": m, "peak_memory_kb": round(peak_b / 1024.0, 1)})
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {path} ({len(rows)} rows)")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [42, 43, 44, 45, 46]

    # 1. RBF_Reocc (5 seeds, d in {0, 50, 200, 500}) over live Kafka (now with RCD & ECPF!)
    print("=== [1/4] RBF_Reocc (5 seeds, d=0,50,200,500) over Live Kafka ===")
    rbf_rows: list[dict[str, Any]] = []
    rbf_methods = ["Oracle", "DDM", "ADWIN", "RCD", "ECPF", "ErrorPool", "CentroidPool", "SGP-NoProact", "SGP-NoVerify", "SGP", "SGP-ADWIN"]
    for d in (0, 50, 200, 500):
        for s in seeds:
            rbf_rows.extend(run_kafka_multi("RBF_Reocc", s, d, rbf_methods))
        print(f"  Completed RBF_Reocc d={d}")
    _write_csv(RESULTS_DIR / "don1_delay_rbf.csv", rbf_rows)

    # 2. Adversarial & Boundary Suite: RBF_Trap, RBF_Trap_Partial, RBF_Trap_Evicted, RBF_Virtual, Agrawal_NonRec, Sine_Reocc
    print("=== [2/4] Adversarial & Boundary Benchmarks over Live Kafka ===")
    adv_rows: list[dict[str, Any]] = []
    for d in (0, 200, 500):
        for s in seeds:
            adv_rows.extend(run_kafka_multi("RBF_Trap", s, d, ["Oracle", "DDM", "ADWIN", "RCD", "ECPF", "ErrorPool", "SGP-NoProact", "SGP-NoVerify", "SGP", "SGP-ADWIN-NoVerify", "SGP-ADWIN"]))
        print(f"  Completed RBF_Trap d={d}")
    for d in (200, 500):
        for s in seeds:
            adv_rows.extend(run_kafka_multi("RBF_Trap_Partial", s, d, ["DDM", "RCD", "ECPF", "SGP-NoVerify", "SGP"]))
        print(f"  Completed RBF_Trap_Partial d={d}")
    for d in (200, 500):
        for s in seeds:
            adv_rows.extend(run_kafka_multi("RBF_Trap_Evicted", s, d, ["DDM", "SGP-K2-NoVerify", "SGP-K2"]))
        print(f"  Completed RBF_Trap_Evicted d={d}")
    for d in (0, 200, 500):
        for s in seeds:
            adv_rows.extend(run_kafka_multi("RBF_Virtual", s, d, ["DDM", "ADWIN", "CentroidPool", "SGP-NoProact", "SGP-NoVerify", "SGP", "SGP-ADWIN"]))
        print(f"  Completed RBF_Virtual d={d}")
    for d in (0, 200):
        for s in seeds:
            adv_rows.extend(run_kafka_multi("Agrawal_NonRec", s, d, ["DDM", "ErrorPool", "CentroidPool", "SGP-NoProact", "SGP"]))
        print(f"  Completed Agrawal_NonRec d={d}")
    for d in (0, 200, 500):
        for s in seeds:
            adv_rows.extend(run_kafka_multi("Sine_Reocc", s, d, ["Oracle", "DDM", "ADWIN", "RCD", "ECPF", "ErrorPool", "CentroidPool", "SGP-NoProact", "SGP", "SGP-ADWIN"]))
        print(f"  Completed Sine_Reocc d={d}")
    _write_csv(RESULTS_DIR / "stage3_trap_virtual_nonrec.csv", adv_rows)

    # 3. Real-World INSECTS + Elec2 (d=0) and Ins_Reocc_Bal (d=200) over live Kafka (now with DDM+CD80, ADWIN+CD80, RCD, ECPF!)
    print("=== [3/4] Real-World INSECTS + Elec2 (d=0, 200) over Live Kafka ===")
    det_rows: list[dict[str, Any]] = []
    for ds in ("Ins_Reocc_Bal", "Ins_Abr_Bal", "Ins_Grad_Bal", "Elec2"):
        det_rows.extend(run_kafka_multi(ds, 42, 0, ["DDM", "DDM+CD80", "SGP", "ADWIN", "ADWIN+CD80", "SGP-ADWIN", "RCD", "ECPF", "ErrorPool", "CentroidPool"]))
        print(f"  Completed {ds} d=0")
    det_rows.extend(
        run_kafka_multi(
            "Ins_Reocc_Bal",
            42,
            200,
            ["DDM", "DDM+CD80", "ADWIN", "ADWIN+CD80", "RCD", "ECPF", "ErrorPool", "CentroidPool", "SGP-NoProact", "SGP-NoVerify", "SGP", "SGP-ADWIN-NoVerify", "SGP-ADWIN"],
        )
    )
    print("  Completed Ins_Reocc_Bal d=200")
    _write_csv(RESULTS_DIR / "don2_detector_agnostic.csv", det_rows)

    # 4. Separate Clean Memory Profile (including M_total with d=200 pending queue)
    print("=== [4/4] Clean Memory Footprint Profile (KB, d=0 and d=200) ===")
    mem_rows = run_memory_profile()
    _write_csv(RESULTS_DIR / "don3_memory_profile.csv", mem_rows)
    for r in mem_rows:
        print(f"  {r['dataset']:13s} d={r['delay']:3d} | {r['method']:12s} | {r['peak_memory_kb']:6.1f} KB")

    print("\n[STAGE 3 LIVE KAFKA BENCHMARKS COMPLETE]")


if __name__ == "__main__":
    main()
