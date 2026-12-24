import math

from finextract.cost import api_cost_per_request, best_rps_under_slo, break_even_requests, gpu_plan
from finextract.gate import check
from finextract.router import simulate

GOLD = {"company": "Acme", "ticker": "ACME", "event_type": "earnings", "direction": "positive", "amount": None}
WRONG = dict(GOLD, direction="negative")


def test_api_cost_and_break_even():
    per_req = api_cost_per_request(400, 60, in_per_m=0.15, out_per_m=0.60)
    assert math.isclose(per_req, (400 * 0.15 + 60 * 0.60) / 1e6)
    assert math.isclose(break_even_requests(0.35, per_req), 0.35 * 730 / per_req)


def test_gpu_plan_rounds_up_and_respects_minimum():
    v = 10 * 730 * 3600  # 10 req/s average
    g = gpu_plan(v, rps_per_gpu=12, gpu_hourly=0.35, peak_to_avg=3.0)
    assert g["gpus"] == 3  # peak 30 req/s / 12 per GPU
    assert gpu_plan(1000, rps_per_gpu=12, gpu_hourly=0.35)["gpus"] == 1


def test_best_rps_under_slo():
    bench = {"levels": [
        {"throughput_rps": 2, "latency_p95_s": 0.4, "errors": 0},
        {"throughput_rps": 9, "latency_p95_s": 1.2, "errors": 0},
        {"throughput_rps": 14, "latency_p95_s": 2.5, "errors": 0},
    ]}
    assert best_rps_under_slo(bench, 1.5) == 9
    assert best_rps_under_slo(bench, 0.1) is None


def _local(i, pred, lp, ok=True):
    return {"id": str(i), "gold": GOLD, "pred": pred if ok else None, "json_ok": ok, "schema_ok": ok, "mean_logprob": lp}


def test_router_escalates_low_confidence_and_invalid():
    local = [_local(0, GOLD, -0.01), _local(1, WRONG, -0.9), _local(2, None, None, ok=False)]
    hosted = {str(i): {"id": str(i), "gold": GOLD, "pred": GOLD, "json_ok": True, "schema_ok": True,
                       "input_tokens": 400, "output_tokens": 60} for i in range(3)}
    schema_only = simulate(local, hosted, None, 0.0, 0.15, 0.60)
    assert math.isclose(schema_only["escalation_rate"], 1 / 3)
    with_conf = simulate(local, hosted, -0.5, 0.0, 0.15, 0.60)
    assert math.isclose(with_conf["escalation_rate"], 2 / 3)
    assert with_conf["exact_match"] == 1.0 and with_conf["micro_f1"] > schema_only["micro_f1"]


def test_gate_min_max_and_missing():
    metrics = {"micro_f1": 0.82, "field_f1": {"event_type": 0.6}, "latency_p95_s": 0.9}
    rows = check(metrics, {"min": {"micro_f1": 0.8, "field_f1.event_type": 0.7, "nope": 1}, "max": {"latency_p95_s": 1.0}})
    result = {name: ok for name, _, _, _, ok in rows}
    assert result == {"micro_f1": True, "field_f1.event_type": False, "nope": False, "latency_p95_s": True}
