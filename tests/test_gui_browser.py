"""Browser smoke test of gui/static/index.html against the backend in --fake mode.

    pip install pytest playwright && python -m playwright install chromium
    python -m pytest tests/test_gui_browser.py
Skipped when playwright is not installed. PW_CHROMIUM=<path> uses an existing Chromium binary.
"""
import os
import sys
import tempfile

import pytest

pw = pytest.importorskip('playwright.sync_api')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'gui'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import runs  # noqa: E402
import server  # noqa: E402
from graphs import bb, line, split  # noqa: E402

PAGE = os.path.join(ROOT, 'gui', 'static', 'index.html')


@pytest.fixture(scope='module')
def browser():
    with pw.sync_playwright() as p:
        exe = os.environ.get('PW_CHROMIUM')
        b = p.chromium.launch(**({'executable_path': exe} if exe else {}))
        yield b
        b.close()


@pytest.fixture(scope='module')
def backend():
    with tempfile.TemporaryDirectory() as d:
        httpd, sched = server.serve(port=0, state_dir=d, fake=True, fake_delay=0.05)
        yield f'http://127.0.0.1:{httpd.server_address[1]}/'
        sched.stop()
        httpd.shutdown()
        httpd.server_close()


def open_page(browser, url, **ctx):
    page = browser.new_context(**ctx).new_page()
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(url)
    page.wait_for_function("document.querySelector('#mode').textContent.length > 0")
    return page, errors


def test_live_mode_schedules_and_finishes_a_job(browser, backend):
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    assert '已連線' in page.text_content('#mode')
    page.wait_for_function("document.querySelector('#pvnote')?.textContent.includes('model_id')")
    page.click('#run')
    page.wait_for_selector('.job')
    page.wait_for_function("document.querySelector('#t-sched').textContent.includes('12/12')", timeout=60000)
    page.click('.job .jh')
    page.click('tr[data-r="0"]')
    page.wait_for_selector('#lc')
    # a graph with mixed backbones runs as the Graph model
    page.select_option('#preset', 'moe')
    page.click('#t-cmd')
    page.wait_for_function("document.querySelector('#pvnote')?.textContent.includes('_Mixed_graph_s')")
    assert '--model Graph --graph_spec' in page.text_content('#cmd')
    assert errors == []


GRAPHS = {
    'dwt': split(), 'mixed': split(models=('DLinear', 'TSMixer')), 'cnn_mixed': split('cnn', models=('TSMixer', 'DLinear')),
    'crop': line(('crop', {'n': 48}), 'norm', bb(), 'denorm'),
    'patch': line('norm', bb(), ('patch', {'len': 16, 'stride': 8}), ('flathead', {'h': 'auto'}), 'denorm'),
    'tproj': line(('tproj', {'n': 30}), bb('iTransformer')), 'transpose': line('transpose', 'transpose', bb()),
    'stacked': line(bb(), bb('TSMixer', out=48), ('tproj', {'n': 96})),
    # wrong ones
    'fixed_out': line(bb(out=48)), 'patch_open': line(bb(), ('patch', {'len': 16, 'stride': 8})),
    'flat_on_tc': line(bb(), ('flathead', {'h': 'auto'})), 'crop_long': line(('crop', {'n': 200}), bb()),
    'idwt_odd': split(op_p={'wavelet': 'haar', 'level': 1}, seq_len=95),
}


def test_page_and_server_agree_on_shapes(browser, backend):
    # every graph the page accepts must be accepted by the server, and the other way round
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    for name, g in GRAPHS.items():
        js = page.evaluate('g => { TSGUI.load(g); const A = TSGUI.analyse(); '
                           'return A.issues.filter(i => i[0] === "e").map(i => i[1]) }', g)
        try:
            runs.normalize({'ds': g['nodes'][0]['p'], 'tr': g['nodes'][-1]['p'], 'graph': g})
            py = []
        except runs.ConfigError as e:
            py = [str(e)]
        assert bool(js) == bool(py), (name, js, py)
    assert errors == []


def test_shape_check_rejects_and_offers_fixes(browser, backend):
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.select_option('#preset', 'mis')
    page.click('.fixb')
    page.wait_for_selector('#pop.on button[data-i]')
    page.click('#pop button[data-i="0"]')
    page.wait_for_function("!document.querySelector('.fixb')")
    assert errors == []


def test_demo_mode_from_file(browser):
    page, errors = open_page(browser, 'file://' + PAGE, viewport={'width': 1400, 'height': 900})
    assert '示範模式' in page.text_content('#mode')
    page.click('#t-sched')
    page.wait_for_selector('.job')
    for t in ('res', 'wav', 'fc'):
        page.click(f'#t-{t}')
    assert errors == []


def test_phone_layout(browser):
    page, errors = open_page(browser, 'file://' + PAGE, viewport={'width': 390, 'height': 844}, has_touch=True, is_mobile=True)
    assert page.is_visible('#inspBtn')
    assert not page.is_visible('#insp')
    page.click('#inspBtn')
    assert page.is_visible('#insp')
    assert page.evaluate('document.documentElement.scrollWidth') <= 390
    assert errors == []
