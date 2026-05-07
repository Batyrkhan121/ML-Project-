import pytest
from sklearn.metrics import f1_score


def test_baselines_run(sample_train_df, sample_val_df):
    try:
        from pqc_ids.models.baselines import train_baselines
    except ImportError:
        pytest.skip("train_baselines not implemented yet")

    models, metrics = train_baselines(sample_train_df, sample_val_df)
    assert len(models) == 3
    assert isinstance(metrics, dict)


def test_metrics_sane(raw_train_df, raw_val_df, tmp_path):
    from pqc_ids.features.schema import BINARY, CONTINUOUS
    from pqc_ids.models.trainer import train

    feat_cols = CONTINUOUS + BINARY
    train_df = raw_train_df[feat_cols + ["label"]].copy()
    val_df = raw_val_df[feat_cols + ["label"]].copy()

    artifact_path = tmp_path / "model.joblib"
    pipeline = train(train_df, val_df, output_path=artifact_path)

    X_val = val_df[feat_cols]
    y_val = val_df["label"]
    y_pred = pipeline.predict(X_val)

    f1 = f1_score(y_val, y_pred, pos_label=1, average="binary", zero_division=0)

    assert 0.0 <= f1 <= 1.0
    assert artifact_path.exists()
