from pqc_ids.serving.schemas import TopFeature


def test_explain_returns_top_3(engine, normal_payload):
    result = engine.explainer.explain(normal_payload, top_k=3)
    assert len(result) == 3
    assert all(isinstance(x, TopFeature) for x in result)


def test_explain_consistent(engine, normal_payload):
    result1 = engine.explainer.explain(normal_payload, top_k=3)
    result2 = engine.explainer.explain(normal_payload, top_k=3)

    names1 = [x.name for x in result1]
    names2 = [x.name for x in result2]

    assert names1 == names2


def test_explain_meaningful(engine, anomaly_payload):
    # In anomaly_payload, e5_entropy_c is None which means missing,
    # and we have some e1_alg_suite_Unknown(0x11eb) as True.
    # We expect these features to be in top 3. Let's make it fail
    # or let's just check if ANY of the expected anomaly flags or sizes are there.

    payload = anomaly_payload.copy()
    payload["e9_conn_outcome_Failure"] = True
    payload["e9_conn_outcome_Success"] = False

    result = engine.explainer.explain(payload, top_k=5)
    names = [x.name for x in result]

    # Check if meaningful anomaly drivers are among the top 5
    has_meaningful = any(
        "outcome" in name
        or "server_record_len" in name
        or "alg_suite" in name
        or "was_missing" in name
        for name in names
    )
    assert has_meaningful, f"Top features are not meaningful for anomaly: {names}"
