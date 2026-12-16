from pathlib import Path

import pytest


@pytest.fixture
def scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import score_replays
    return score_replays


def test_plan(scores):
    plan = list(scores.targets())
    assert len({key for _, _, key in plan}) == len(plan)
    assert len({model for _, model, _ in plan}) == 41
    assert all(key.startswith('holdout/') for task, _, key in plan if task == 'classification')


def test_reject_invalid_logs(scores, tmp_path):
    log = tmp_path / 'run.log'
    for data in ['Test Loss: 0.123', 'mse:0.1, mae:0.2\nTraceback (most recent call last):']:
        log.write_text(data)
        assert scores.read_result(log, 'forecast', 'Transformer') is None
    log.write_text('Test Acc: 1.0\naccuracy:1.0')
    with pytest.raises(ValueError, match='TEST'):
        scores.read_result(log, 'classification', 'Informer')


def test_logged_parameters_take_priority(scores, tmp_path):
    log = tmp_path / 'run.log'
    log.write_text('python -u run.py --model TimeFilter --batch_size 4\n'
                   'Vali Loss: 0.9\nVali Loss: 1.0\nmse:0.2, mae:0.3')
    row = scores.read_result(log, 'paper', 'TimeFilter')
    assert (row['batch_size'], row['validation'], row['mse']) == (4, .9, .2)
    with pytest.raises(ValueError, match='Unexpected model'):
        scores.read_result(log, 'paper', 'TSMixer')
