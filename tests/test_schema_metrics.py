from finextract.metrics import norm_value, score
from finextract.schema import parse_output

GOLD = {"company": "Apple Inc.", "ticker": "AAPL", "event_type": "earnings", "direction": "positive", "amount": "$2.3 billion"}


def rec(pred, gold=GOLD, ok=True):
    return {"gold": gold, "pred": pred, "json_ok": ok, "schema_ok": ok}


def test_parse_plain_fenced_and_chatty():
    raw = '{"company": "Apple", "ticker": "$aapl", "event_type": "Earnings", "direction": "positive", "amount": null}'
    for text in (raw, f"```json\n{raw}\n```", f"Sure! Here it is: {raw} Hope that helps."):
        label, json_ok, schema_ok = parse_output(text)
        assert json_ok and schema_ok
        assert label["ticker"] == "AAPL" and label["event_type"] == "earnings"


def test_parse_rejects_bad_enum_and_junk():
    label, json_ok, schema_ok = parse_output('{"company": "X", "event_type": "rumour", "direction": "up"}')
    assert json_ok and not schema_ok and label is None
    assert parse_output("no json here") == (None, False, False)


def test_norm_value():
    assert norm_value("company", "Apple Inc.") == norm_value("company", "apple")
    assert norm_value("amount", "$2.3 billion") == norm_value("amount", "2.3B") == "2.3b"
    assert norm_value("ticker", "NASDAQ:aapl") == "AAPL"
    assert norm_value("amount", "N/A") is None


def test_perfect_and_normalised_match():
    assert score([rec(dict(GOLD))])["micro_f1"] == 1.0
    m = score([rec(dict(GOLD, company="apple", ticker="aapl", amount="2.3B"))])
    assert m["micro_f1"] == 1.0 and m["exact_match"] == 1.0


def test_invalid_output_counts_as_misses():
    m = score([rec(None, ok=False)])
    assert m["micro_recall"] == 0.0 and m["schema_valid_rate"] == 0.0 and m["exact_match"] == 0.0


def test_hallucinated_field_is_false_positive():
    gold = dict(GOLD, ticker=None)
    m = score([rec(dict(gold, ticker="XYZ"), gold=gold)])
    assert m["field_f1"]["ticker"] == 0.0
    assert m["field_f1"]["company"] == 1.0
    assert m["exact_match"] == 0.0


def test_parse_batch_output_maps_by_index_and_drops_invalid():
    from finextract.schema import parse_batch_output

    raw = ('{"items": [{"i": 2, "company": "B", "ticker": null, "event_type": "mna", "direction": "neutral", "amount": null},'
           ' {"i": 1, "company": "A", "ticker": "$aa", "event_type": "Earnings", "direction": "positive", "amount": "5%"},'
           ' {"i": 3, "company": "C", "event_type": "rumour", "direction": "positive"}]}')
    out = parse_batch_output(raw, 4)
    assert out[0]["company"] == "A" and out[0]["ticker"] == "AA" and out[0]["event_type"] == "earnings"
    assert out[1]["event_type"] == "mna"
    assert out[2] is None and out[3] is None
    assert parse_batch_output("not json", 2) == [None, None]


def test_html_escaped_ampersand_scores_equal():
    from finextract.metrics import norm_value

    assert norm_value("company", "AT&amp;T") == norm_value("company", "AT&T")
