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
        # keep the repo's real result file out: runs already in it are shown as finished without a loss curve
        saved, runs.RESULT_FILE = runs.RESULT_FILE, os.path.join(d, 'result_long_term_forecast.txt')
        saved_user, runs.dataset_table.USER_DIR = runs.dataset_table.USER_DIR, os.path.join(d, 'user')  # uploads
        httpd, sched = server.serve(port=0, state_dir=d, fake=True, fake_delay=0.05)
        yield f'http://127.0.0.1:{httpd.server_address[1]}/'
        sched.stop()
        httpd.shutdown()
        httpd.server_close()
        runs.RESULT_FILE = saved
        runs.dataset_table.USER_DIR = saved_user


def open_page(browser, url, tour=False, **ctx):
    context = browser.new_context(**ctx)
    if not tour:  # the first-run tour would cover the page; tests that want it pass tour=True
        context.add_init_script("try{localStorage.setItem('tsgui-tour','done')}catch(e){}")
    page = context.new_page()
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


def tour_title(page):
    return page.text_content('#tourBox.on h2')


def test_tour_starts_once_and_can_be_skipped(browser, backend):
    page, errors = open_page(browser, backend, tour=True, viewport={'width': 1400, 'height': 900})
    page.wait_for_selector('#tourBox.on')
    assert '歡迎' in tour_title(page)
    page.click('#tourBox [data-t="skip"]')
    assert not page.is_visible('#tourBox')
    assert page.evaluate("localStorage.getItem('tsgui-tour')") == 'skipped'
    page.reload()
    page.wait_for_function("document.querySelector('#mode').textContent.length > 0")
    page.wait_for_timeout(300)
    assert not page.is_visible('#tourBox')  # remembered
    page.click('#tourBtn')  # replay on demand
    page.wait_for_selector('#tourBox.on')
    page.keyboard.press('Escape')
    assert not page.is_visible('#tourBox')
    assert errors == []


def test_tour_waits_for_the_user_and_moves_on(browser, backend):
    page, errors = open_page(browser, backend, tour=True, viewport={'width': 1400, 'height': 900})
    page.wait_for_selector('#tourBox.on')
    page.click('#tourBox [data-t="next"]')
    assert tour_title(page) == '從範本開始' and page.is_visible('#tourSpot')
    page.select_option('#preset', 'mis')  # the step's task: it turns green, then the tour moves on
    page.wait_for_function("document.querySelector('#tourBox h2').textContent === '形狀檢查'")
    page.click('.fixb')
    page.wait_for_function("document.querySelector('#tourBox h2').textContent === '自動找修正'")
    page.click('#pop button[data-i="0"]')
    page.wait_for_function("document.querySelector('#tourBox h2').textContent === '元件庫'")
    page.click('#pal .chip')
    page.wait_for_function("document.querySelector('#tourBox h2').textContent === '選取節點'")
    page.click('#tourBox [data-t="next"]')  # a step can also be passed over
    assert tour_title(page) == '屬性面板'
    page.click('#tourBox [data-t="prev"]')
    assert tour_title(page) == '選取節點'
    page.click('#tourBox [data-t="next"]')
    page.click('#tourBox [data-t="next"]')
    assert tour_title(page) == '用自己的資料'
    page.click('.node:has-text("資料集")')
    page.wait_for_function("document.querySelector('#tourBox h2').textContent === '產生的指令'")
    for _ in range(3):
        page.click('#tourBox [data-t="next"]')
    assert tour_title(page) == '排程器'
    page.click('#t-sched')
    page.wait_for_function("document.querySelector('#tourBox h2').textContent === '看結果'")
    page.click('#tourBox [data-t="next"]')
    page.click('#tourBox [data-t="finish"]')
    assert not page.is_visible('#tourBox')
    assert page.evaluate("localStorage.getItem('tsgui-tour')") == 'done'
    assert errors == []


def test_tour_on_phone(browser):
    page, errors = open_page(browser, 'file://' + PAGE + '?tour=1', tour=True,
                             viewport={'width': 390, 'height': 844}, has_touch=True, is_mobile=True)
    page.wait_for_selector('#tourBox.on')
    for _ in range(16):
        box = page.evaluate("(r => [r.left, r.right, r.top, r.bottom])(document.querySelector('#tourBox').getBoundingClientRect())")
        assert box[0] >= 0 and box[1] <= 390 and box[2] >= 0 and box[3] <= 844, box
        if page.is_visible('#tourBox [data-t="finish"]'):
            break
        page.click('#tourBox [data-t="next"]')
    assert page.evaluate('document.documentElement.scrollWidth') <= 390
    assert errors == []


def test_upload_own_csv(browser, backend, tmp_path):
    from test_gui import hourly_csv
    f = tmp_path / 'my-sales.csv'
    f.write_text(hourly_csv(3000))
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.click('.node:has-text("資料集")')
    page.set_input_files('#upFile', str(f))
    page.click('[data-act="upload"]')  # no name given: taken from the file name
    page.wait_for_function("document.querySelector('#f-data')?.value === 'mysales'")
    assert '3 通道' in page.text_content('#insp')
    page.click('#t-cmd')
    page.wait_for_function("document.querySelector('#pvnote')?.textContent.includes('mysales_96_96')")
    assert '--target=y --freq h' in page.text_content('#cmd')
    page.on('dialog', lambda d: d.accept())
    page.click('[data-act="deluser"]')
    page.wait_for_function("document.querySelector('#f-data')?.value !== 'mysales'")
    assert errors == []


def test_results_relative_to_seasonal_naive(browser, backend):
    tail = '_X_ETTh1_ftM_sl96_pl96_Exp_0'
    with open(runs.RESULT_FILE, 'a') as f:
        for mid, m in [('ETTh1_96_96_SNaive_base_s0', 0.5), ('ETTh1_96_96_Naive_base_s0', 1.0),
                       ('ETTh1_96_96_DLinear_dwt_s2021', 0.4)]:
            f.write(f'long_term_forecast_{mid}{tail}  \nmse:{m}, mae:0.4, dtw:Not calculated\n\n')
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.click('#t-res')
    page.wait_for_selector('#rm')
    page.select_option('#rm', 'rel')
    page.wait_for_function("[...document.querySelectorAll('#p-res table.hm td')].some(t => t.textContent.includes('%'))")
    cells = page.eval_on_selector_all('#p-res table.hm td', 'els => els.map(e => e.textContent)')
    assert '-20.0%' in cells and '100.0%' in cells  # DLinear dwt 0.4 vs 0.5; Naive 1.0 vs 0.5
    assert '還沒有' in page.text_content('#rbase')  # other datasets lack baselines
    page.click('#rbase')
    page.wait_for_function("document.querySelector('#t-sched').getAttribute('aria-selected') === 'true'")
    page.wait_for_selector('.job:has-text("基準")')
    assert errors == []


def test_export_import_and_replay(browser, backend, tmp_path):
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.select_option('#preset', 'moe')  # mixed backbones: a Graph-model experiment
    page.wait_for_function("document.querySelector('#pvnote')?.textContent.includes('_Mixed_graph_s')")
    with page.expect_download() as dl:
        page.click('#expBtn')
    path = tmp_path / 'exp.json'
    dl.value.save_as(path)
    import json
    o = json.loads(path.read_text())
    assert o['format'] == 'tsgui-experiment' and o['version'] == 1 and o['runs'][0]['mid'].startswith('ETTh1_96_96_Mixed_graph_s')
    n_nodes = len(o['graph']['nodes'])
    page.select_option('#preset', 'base')
    assert page.evaluate('document.querySelectorAll(".node").length') != n_nodes
    page.set_input_files('#impFile', str(path))
    page.wait_for_function(f'document.querySelectorAll(".node").length === {n_nodes}')
    page.click('#t-cmd')
    page.wait_for_function("document.querySelector('#pvnote')?.textContent.includes('_Mixed_graph_s')")
    # broken files are refused with a message and leave the canvas alone
    page.evaluate("window.TSGUI.importExp('{\"format\":\"other\"}')")
    assert 'format' in page.text_content('#toast')
    page.evaluate("window.TSGUI.importExp(JSON.stringify({format:'tsgui-experiment',version:1,graph:{nodes:[{id:'n1',type:'evil'}],edges:[]}}))")
    assert '不認得的節點' in page.text_content('#toast')
    assert page.evaluate('document.querySelectorAll(".node").length') == n_nodes
    # values of the wrong type are replaced, never rendered as HTML
    bad = {'format': 'tsgui-experiment', 'version': 1, 'graph': {'nodes': [
        {'id': 'n1', 'type': 'dataset', 'x': 'zz', 'y': 0, 'p': {'data': 'ETTh1', 'seq_len': '<b>x</b>', 'pred': ['<img src=x onerror=alert(1)>', 96]}},
        {'id': 'n2', 'type': 'trainer', 'x': 300, 'y': 0, 'p': {'prob': '<script>', 'seeds': 7}}], 'edges': []}}
    page.evaluate('o => window.TSGUI.importExp(JSON.stringify(o))', bad)
    page.wait_for_function('document.querySelectorAll(".node").length === 2')
    assert page.evaluate('document.querySelectorAll("#world img, #p-sched img").length') == 0
    assert '<b>' not in page.inner_html('#world')
    page.click('.node:has-text("訓練 / 評估")')
    assert page.input_value('#f-prob') == '點預測'
    assert errors == []
    # the same file runs without the GUI and gives the commands the server previewed
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import run_experiment
    import io
    from contextlib import redirect_stdout
    out = io.StringIO()
    with redirect_stdout(out):
        run_experiment.main([str(path), '--dry_run', '--graph_dir', str(tmp_path / 'graphs')])
    assert o['runs'][0]['mid'] in out.getvalue()


def test_parallel_slots_live(browser, backend):
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.click('#t-sched')
    page.fill('#slG', '0 1')
    page.fill('#slP', '2')
    page.click('#slSet')
    page.wait_for_function("document.querySelector('#slNames').textContent.includes('4 個')")
    page.select_option('#preset', 'base')
    page.click('#run')
    page.wait_for_function("document.querySelectorAll('#schedBody .sbar > div:last-child > div').length >= 2", timeout=20000)
    assert 'GPU 1' in page.text_content('#schedBody .sbar')
    page.fill('#slG', '')
    page.fill('#slP', '1')
    page.click('#slSet')  # back to one CPU slot for the other tests
    page.wait_for_function("document.querySelector('#slNames').textContent.includes('CPU #1')")
    assert errors == []


def test_parallel_slots_demo(browser):
    page, errors = open_page(browser, 'file://' + PAGE, viewport={'width': 1400, 'height': 900})
    page.click('#t-sched')
    page.fill('#slG', '0')
    page.fill('#slP', '3')
    page.click('#slSet')
    page.wait_for_function("document.querySelector('#t-sched').textContent.includes('×3')", timeout=10000)
    assert errors == []


def test_traits_tab(browser, backend):
    page, errors = open_page(browser, 'file://' + PAGE, viewport={'width': 1400, 'height': 900})
    page.click('#t-trait')
    assert page.eval_on_selector_all('#p-trait tbody tr', 'r => r.length') >= 7  # demo: the real values
    assert 'Exchange' in page.text_content('#p-trait')
    page, errors2 = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.click('.node:has-text("資料集")')
    page.click('[data-open="trait"]')
    page.wait_for_selector('#p-trait.on tbody tr')
    page.wait_for_function("!document.querySelector('#p-trait').textContent.includes('…')", timeout=60000)
    assert errors == [] and errors2 == []


def test_probabilistic_forecast(browser, backend):
    page, errors = open_page(browser, backend, viewport={'width': 1400, 'height': 900})
    page.select_option('#preset', 'base')
    page.click('.node:has-text("訓練 / 評估")')
    page.select_option('#f-prob', 'quantile')
    page.fill('#f-seeds', '7')
    page.press('#f-seeds', 'Tab')
    page.click('#t-cmd')
    page.wait_for_function("document.querySelector('#pvnote')?.textContent.includes('_cfg-pq')")
    assert '--model Prob --prob_model DLinear --prob_head quantile' in page.text_content('#cmd')
    page.click('#run')  # switches to the scheduler tab
    page.wait_for_function("document.querySelector('#t-sched').getAttribute('aria-selected') === 'true'")
    page.click('.job:has-text("ETTh1") >> nth=-1')
    page.wait_for_function("[...document.querySelectorAll('table.rt th')].some(t => t.textContent === 'CRPS')")
    page.wait_for_function("[...document.querySelectorAll('table.rt tbody tr')].some(r => r.cells[6]?.textContent)", timeout=30000)
    assert errors == []
    demo, errors2 = open_page(browser, 'file://' + PAGE, viewport={'width': 1400, 'height': 900})
    demo.click('#t-fc')
    assert demo.eval_on_selector('#fp polygon', 'p => p.getAttribute("points").length') > 100
    assert errors2 == []
