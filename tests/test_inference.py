from pqc_ids.serving.schemas import HandshakeFeatures, PredictionResponse


def test_predict_one(engine, normal_payload):
    features = HandshakeFeatures(**normal_payload)
    result = engine.predict(features)
    assert isinstance(result, PredictionResponse)
    assert isinstance(result.label, str)
    assert isinstance(result.probability, float)
    assert isinstance(result.top_features, list)
    assert isinstance(result.latency_ms, float)
    assert isinstance(result.model_version, str)


def test_predict_consistency(engine, normal_payload):
    features = HandshakeFeatures(**normal_payload)
    res1 = engine.predict(features)
    res2 = engine.predict(features)
    assert res1.probability == res2.probability
    assert res1.label == res2.label
    assert len(res1.top_features) == len(res2.top_features)


def test_predict_anomaly_high_proba(engine, anomaly_payload):
    # Modified payload to force failure outcome
    payload = anomaly_payload.copy()
    payload["e9_conn_outcome_Failure"] = True
    payload["e9_conn_outcome_Success"] = False

    features = HandshakeFeatures(**payload)
    result = engine.predict(features)
    assert result.probability > 0.7
