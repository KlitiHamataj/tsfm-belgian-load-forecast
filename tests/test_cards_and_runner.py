import pytest

from tsbench.cards import load_all_cards
from tsbench.config import Experiment
from tsbench.registry import expand_models
from tsbench.runner import expand_cells, validate_covariate_set


def test_cards_resolve_and_adapters_import():
    cards = load_all_cards()
    assert {"chronos-2", "chronos-3-synth-small", "chronos-3-synth-base", "chronos-3-small", "timestral-5m", "timestral-28m", "timestral-123m", "timestral-209m", "elia_reference"} <= set(cards)
    for c in cards.values():
        assert 0.5 in c.outputs.levels and c.adapter_class() and c.adapter_version >= 1
        if c.family == "timestral":
            assert c.max_context == 32768 and len(c.outputs.levels) == 21 and len(c.revision) == 40


def test_covariate_set_validation(protocol):
    cards = load_all_cards()
    validate_covariate_set(cards["chronos-2"], "full", protocol)
    with pytest.raises(ValueError):
        validate_covariate_set(cards["last_value"], "full", protocol)
    with pytest.raises(ValueError):
        validate_covariate_set(cards["chronos-2"], "nonexistent", protocol)


def test_groups_exclude_and_context_policy(protocol):
    cards = load_all_cards()
    exp = Experiment(name="t", models=["chronos-2", {"group": "timestral-all"}, {"group": "baselines"}],
                     exclude=["timestral-5m"], covariate_sets=["none", "full"], contexts_days=[60, 90],
                     context_policy="skip")
    ids = expand_models(exp, cards)
    assert "timestral-5m" not in ids and "timestral-28m" in ids
    cells = expand_cells(exp, protocol, cards, ids)
    assert len([c for c in cells if c.model_id == "last_value"]) == 1  # baselines run once
    skipped = [c for c in cells if c.skip_reason]
    assert {(c.model_id, c.context_days) for c in skipped} == {("chronos-2", 90)}  # 8640 > 8192


def test_run_cell_resumes_from_checkpoint(protocol, df, tmp_path, monkeypatch):
    """A cell stopped mid-run resumes from its chunk checkpoints and matches an uninterrupted run."""
    import json

    import pandas as pd

    import tsbench.runner as R
    from tsbench.windows import window_specs

    card = load_all_cards()["daily_persistence"]
    exp = Experiment(name="t", models=[card.id])
    cell = R.Cell(card.id, "default", None)
    specs = window_specs(protocol)

    def run(root, adapter):
        monkeypatch.setattr(R, "RUNS", root)
        return R.run_cell(adapter, card, cell, exp, protocol, df, specs, "rid", 0.0, 1)

    def adapter():
        a = card.adapter_class()(card)
        a.load(R.resolve_params(card, exp), "cpu")
        return a

    ref = run(tmp_path / "a", adapter())

    class Crash(Exception):
        pass

    crashing, calls = adapter(), {"n": 0}
    orig = crashing.predict

    def predict(batch):
        calls["n"] += 1
        if calls["n"] == 3:
            raise Crash
        return orig(batch)

    crashing.predict = predict  # type: ignore[method-assign]
    with pytest.raises(Crash):
        run(tmp_path / "b", crashing)
    part = tmp_path / "b" / card.id / "default" / "partial" / "rid"
    assert len(list(part.glob("chunk_*.json"))) == 2  # two chunks of 64 saved before the crash

    res = run(tmp_path / "b", adapter())
    assert res["run_meta"]["windows_resumed_from_checkpoint"] == 128
    assert not (tmp_path / "b" / card.id / "default" / "partial").exists()
    pd.testing.assert_frame_equal(res["points"].reset_index(drop=True), ref["points"].reset_index(drop=True))
    pd.testing.assert_frame_equal(res["windows"], ref["windows"])
    assert json.dumps(res["metrics"], sort_keys=True) == json.dumps(ref["metrics"], sort_keys=True)


def test_contamination_mark():
    cards = load_all_cards()
    base = cards["chronos-2"].model_copy()
    mark = lambda c: c.contamination_mark("2025-01-01", "2025-12-31")  # noqa: E731
    assert mark(base.model_copy(update={"weights_date": "2025-10-30", "training_data_disclosed": True})) == ""
    assert mark(base.model_copy(update={"weights_date": "2026-10-15", "training_data_disclosed": False})) == "†"
    assert mark(base.model_copy(update={"weights_date": "2026-10-15", "training_data_disclosed": True})) == ""
    # trained on the target series into the scored period: ‡, even when † would also apply
    assert mark(base.model_copy(update={"target_data_until": "2025-01-15", "training_data_disclosed": True})) == "‡"
    assert mark(base.model_copy(update={"target_data_until": "2025-01-15", "weights_date": "2026-10-15",
                                        "training_data_disclosed": False})) == "‡"
    assert mark(base.model_copy(update={"target_data_until": "2024-12-31"})) == ""
