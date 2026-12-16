"""Opt-in real GUI run. Requires ETTh1 and the training environment.

TSLIB_REAL_GUI=1 python -m pytest tests/test_gui_real.py
"""
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gui'))
from graphs import bb, line
import server


@pytest.mark.skipif(os.getenv('TSLIB_REAL_GUI') != '1', reason='opt-in GPU / ETTh1 integration')
def test_real_forecast(tmp_path):
    assert (ROOT / 'dataset/ETT-small/ETTh1.csv').is_file()
    for entry in ('run.py', 'models', 'layers', 'dataset', 'utils', 'exp', 'data_provider'):
        (tmp_path / entry).symlink_to(ROOT / entry, target_is_directory=entry != 'run.py')
    http, scheduler = server.serve(port=0, state_dir=str(tmp_path / 'state'))
    scheduler.root = str(tmp_path)

    def api(path, body=None):
        req = Request(f'http://127.0.0.1:{http.server_port}/api/{path}',
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    try:
        assert len(api('sample?ds=ETTh1')['values']) == 192
        graph = line(bb())
        cfg = dict(graph=graph, ds=graph['nodes'][0]['p'], tr=graph['nodes'][-1]['p'])
        assert '--model DLinear' in api('preview', {'cfg': cfg})['runs'][0]['cmd']
        job = api('jobs', dict(name='DLinear live', cfg=cfg))['id']
        api(f'jobs/{job}/pause', {})  # stops the run if it already started; it waits until resumed
        assert api('state')['jobs'][0]['runs'][0]['st'] == 'wait'
        api(f'jobs/{job}/resume', {})
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            run = api('state')['jobs'][0]['runs'][0]
            if run['st'] not in ('wait', 'run'):
                break
            time.sleep(.25)
        log = api('log?job=' + job)['text']
        assert run['st'] == 'done' and run['tl'] and run['vl'], log[-2000:]
        forecast = api('forecast?job=' + job)
        assert len(forecast['pred']) == len(forecast['true']) == 96
        assert api('summary')['ETTh1']['DLinear']['base'] == pytest.approx(run['mse'], abs=1e-4)
    finally:
        scheduler.stop()
        http.shutdown()
        http.server_close()
