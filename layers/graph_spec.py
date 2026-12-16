"""Graph specs for models/Graph.py: validation and shape inference, without torch.

A spec is the part of a GUI graph that feeds the trainer: a dataset node (the model input), a trainer node
(the model output) and the processing nodes between them. The GUI server validates the browser's graph with
`clean()` and stores the result as JSON; run.py loads it with `--model Graph --graph_spec <file>` and
models/Graph.py builds one module per node from the shapes `infer()` returns. The same rules are mirrored in
gui/static/index.html (keep both in step; tests/test_gui_browser.py compares them).

Shapes: ('TC', (T, C)), ('CT', (C, T)) or ('CNL', (C, N, Lp)), batch left out. Each shape also carries
  chain: the sub-band transforms the time axis went through, [(op, node_id, k)], so a backbone (or flat head)
         with out='auto' knows which length corresponds to pred_len, and idwt/icnn know their partner;
  norms: the open instance norms, [(node_id, channel_map)], so a denorm knows whose statistics to use
         and which channels survived a channel selection.
"""
import hashlib
import json
import math
import re

# Same list as layers/MultiRes_Branch.SUPPORTED_BACKBONES (checked by tests/test_graph.py).
BACKBONES = ('DLinear', 'TSMixer', 'Transformer', 'Autoformer', 'TimeMixer', 'iTransformer', 'PatchTST', 'TimesNet')
WAVELET_LEN = {'haar': 2, 'db2': 4, 'db4': 8, 'sym4': 8}
SPEC_VERSION = 1

NAMES = {'dataset': '資料集', 'norm': 'Instance Norm', 'dwt': 'DWT 分解', 'cnn': 'CNN 濾波器組', 'backbone': 'Backbone',
         'idwt': 'IDWT 重建', 'icnn': 'CNN 合成', 'denorm': '反正規化', 'transpose': '轉置 T↔C', 'crop': '時間裁切',
         'tproj': '時間線性投影', 'chsel': '通道選擇', 'patch': 'Patch 切塊', 'flathead': '攤平投影頭', 'trainer': '訓練 / 評估'}
INS = {'dataset': (), 'norm': ('x',), 'dwt': ('x',), 'cnn': ('x',), 'backbone': ('x',), 'idwt': ('a', 'd'),
       'icnn': ('a', 'd'), 'denorm': ('x',), 'transpose': ('x',), 'crop': ('x',), 'tproj': ('x',), 'chsel': ('x',),
       'patch': ('x',), 'flathead': ('x',), 'trainer': ('x',)}
OUTS = {'dataset': ('x',), 'dwt': ('a', 'd'), 'cnn': ('a', 'd'), 'trainer': ('r',)}
VIEWS = ('results', 'forecast', 'wavview')  # display-only nodes, never part of a spec
TOOLS = ('transpose', 'crop', 'tproj', 'chsel', 'patch', 'flathead')
ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,32}$')
MAX_NODES = 200


class SpecError(ValueError):
    """The graph cannot be built (message is shown to the user)."""


def dwt_len(n, k):
    return (n + k - 1) // 2


def idwt_len(m, k):
    return 2 * m - k + 2


def cnn_len(n):
    return math.ceil(n / 2)


def len_of(chain, p):
    """Length that corresponds to p after the sub-band transforms in `chain`."""
    for op, _, k in chain:
        p = dwt_len(p, k) if op == 'dwt' else cnn_len(p)
    return p


def _int(v, what, lo, hi):
    if isinstance(v, bool):
        raise SpecError(f'{what} 要是整數，收到 {v!r}')
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise SpecError(f'{what} 要是整數，收到 {v!r}')
    if f != int(f) or not lo <= f <= hi:
        raise SpecError(f'{what} 要是 {lo}…{hi} 的整數，收到 {v!r}')
    return int(f)


def _auto(v, what):
    return 'auto' if str(v).strip() == 'auto' else _int(v, what, 1, 100000)


def _params(t, p):
    """Checked parameters of one node; only these reach the model."""
    p = p if isinstance(p, dict) else {}
    if t == 'dwt':
        if p.get('wavelet', 'db2') not in WAVELET_LEN:
            raise SpecError(f'不支援的 wavelet：{p.get("wavelet")!r}')
        if _int(p.get('level', 1), 'DWT level', 1, 1) != 1:
            raise SpecError('多層分解請串接多個 DWT 節點')
        return {'wavelet': p.get('wavelet', 'db2')}
    if t == 'cnn':
        k = _int(p.get('kernel', 4), 'CNN kernel', 2, 64)
        if k % 2:
            raise SpecError('CNN kernel 必須是偶數')
        init = p.get('init', 'db2')
        if init not in ('db2', 'random'):
            raise SpecError(f'不支援的 CNN 初始化：{init!r}')
        if init == 'db2' and k != WAVELET_LEN['db2']:
            raise SpecError(f'從 db2 初始化時 kernel 必須是 {WAVELET_LEN["db2"]}（收到 {k}）；其他 kernel 請用 random')
        return {'kernel': k, 'init': init, 'freeze': p.get('freeze') in ('是', True, 1, '1')}
    if t == 'backbone':
        if p.get('model') not in BACKBONES:
            raise SpecError(f'不支援的 backbone：{p.get("model")!r}')
        return {'model': p['model'], 'd_model': _int(p.get('d_model', 512), 'd_model', 1, 8192),
                'e_layers': _int(p.get('e_layers', 2), 'e_layers', 1, 64), 'out': _auto(p.get('out', 'auto'), '輸出長度')}
    if t in ('crop', 'tproj'):
        return {'n': _int(p.get('n'), 'N', 1, 100000)}
    if t == 'chsel':
        return {'idx': _int(p.get('idx', -1), '通道索引', -100000, 100000)}
    if t == 'patch':
        return {'len': _int(p.get('len', 16), 'patch 長度', 1, 100000), 'stride': _int(p.get('stride', 8), 'stride', 1, 100000)}
    if t == 'flathead':
        return {'h': _auto(p.get('h', 'auto'), 'H')}
    return {}


def clean(graph):
    """Browser graph -> spec: checked node params, only the nodes the trainer depends on, stable ids.

    The result is plain JSON and does not depend on node positions, so equal graphs give equal specs.
    """
    if isinstance(graph, str):
        try:
            graph = json.loads(graph)
        except ValueError:
            raise SpecError('圖形資料不是 JSON')
    if not isinstance(graph, dict) or not isinstance(graph.get('nodes'), list) or not isinstance(graph.get('edges'), list):
        raise SpecError('缺少圖形資料')
    if len(graph['nodes']) > MAX_NODES:
        raise SpecError(f'節點太多（上限 {MAX_NODES}）')
    nodes = {}
    for n in graph['nodes']:
        if not isinstance(n, dict) or not ID_RE.match(str(n.get('id', ''))):
            raise SpecError('節點 id 不合法')
        if n['id'] in nodes:
            raise SpecError(f'節點 id 重複：{n["id"]}')
        t = n.get('type')
        if t not in NAMES and t not in VIEWS:
            raise SpecError(f'不認得的節點類型：{t!r}')
        nodes[n['id']] = n
    feeding = {}  # (node, in port) -> (node, out port)
    for e in graph['edges']:
        if not isinstance(e, dict):
            raise SpecError('連線資料不合法')
        a, b = nodes.get(e.get('a')), nodes.get(e.get('b'))
        if a is None or b is None:
            raise SpecError('連線接到不存在的節點')
        if b['type'] in VIEWS:
            continue
        if a['type'] in VIEWS or e.get('ap') not in OUTS.get(a['type'], ('x',)) or e.get('bp') not in INS[b['type']]:
            raise SpecError(f'{NAMES.get(b["type"], b["type"])} 的連線埠不合法')
        if (b['id'], e['bp']) in feeding:
            raise SpecError(f'{NAMES[b["type"]]} 的輸入「{e["bp"]}」接了不只一條線')
        feeding[(b['id'], e['bp'])] = (a['id'], e['ap'])
    trainers = [n for n in nodes.values() if n['type'] == 'trainer']
    if len(trainers) != 1:
        raise SpecError('圖中要剛好一個「訓練 / 評估」節點')
    # depth-first from the trainer: post-order gives a topological order, a grey node means a cycle
    order, state = [], {}

    def visit(nid):
        if state.get(nid) == 1:
            raise SpecError('圖中有迴圈')
        if state.get(nid) == 2:
            return
        state[nid] = 1
        n = nodes[nid]
        for port in INS[n['type']]:
            src = feeding.get((nid, port))
            if src is None:
                raise SpecError(f'{NAMES[n["type"]]}：輸入「{port}」沒有接線')
            visit(src[0])
        state[nid] = 2
        order.append(nid)

    visit(trainers[0]['id'])
    datasets = [i for i in order if nodes[i]['type'] == 'dataset']
    if len(datasets) != 1:
        raise SpecError('訓練節點上游要剛好一個資料集')
    if not any(nodes[i]['type'] == 'backbone' for i in order):
        raise SpecError('訓練節點上游沒有 backbone')
    ids = {old: f'n{i}' for i, old in enumerate(order)}
    out_nodes = []
    for old in order:
        n = nodes[old]
        try:
            p = _params(n['type'], n.get('p'))
        except SpecError as e:
            raise SpecError(f'{NAMES[n["type"]]}：{e}')
        ins = {port: [ids[feeding[(old, port)][0]], feeding[(old, port)][1]] for port in INS[n['type']]}
        out_nodes.append({'id': ids[old], 'type': n['type'], 'p': p, 'in': ins})
    return {'version': SPEC_VERSION, 'nodes': out_nodes}


def spec_hash(spec):
    return hashlib.sha1(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _shape(kind, dims, chain=(), norms=()):
    return {'kind': kind, 'dims': tuple(dims), 'chain': tuple(chain), 'norms': tuple(norms)}


def fmt(s):
    names = {'TC': ('T', 'C'), 'CT': ('C', 'T'), 'CNL': ('C', 'N', 'Lp')}[s['kind']]
    return '[B, ' + ', '.join(f'{a}={v}' for a, v in zip(names, s['dims'])) + ']'


def infer(spec, seq_len, channels, pred_len, ms=False):
    """Output shape of every node for one pred_len: {node_id: {port: shape}}. Raises SpecError."""
    out = {}
    for n in spec['nodes']:
        t, p, name = n['type'], n['p'], NAMES[n['type']]
        ins = {port: out[src][sp] for port, (src, sp) in n['in'].items()}
        x = ins.get('x') or ins.get('a')

        def need_tc(s=x, port='x'):
            if s['kind'] != 'TC':
                raise SpecError(f'{name}「{port}」：需要 [B, T, C]，收到 {fmt(s)}')
            return s['dims']

        if t == 'dataset':
            o = {'x': _shape('TC', (seq_len, channels))}
        elif t == 'norm':
            T, C = need_tc()
            o = {'x': _shape('TC', (T, C), x['chain'], x['norms'] + ((n['id'], tuple(range(C))),))}
        elif t == 'denorm':
            need_tc()
            if not x['norms']:
                raise SpecError(f'{name}：上游沒有對應的 Instance Norm')
            o = {'x': _shape('TC', x['dims'], x['chain'], x['norms'][:-1])}
        elif t in ('dwt', 'cnn'):
            T, C = need_tc()
            k = WAVELET_LEN[p['wavelet']] if t == 'dwt' else p['kernel']
            b = _shape('TC', (dwt_len(T, k) if t == 'dwt' else cnn_len(T), C), x['chain'] + ((t, n['id'], k),), x['norms'])
            if b['dims'][0] < 1:
                raise SpecError(f'{name}：輸入太短')
            o = {'a': b, 'd': b}
        elif t in ('idwt', 'icnn'):
            a, d = ins['a'], ins['d']
            need_tc(a, 'a')
            need_tc(d, 'd')
            op = t[1:]
            top_a, top_d = (a['chain'][-1] if a['chain'] else None), (d['chain'][-1] if d['chain'] else None)
            if not top_a or top_a[0] != op:
                raise SpecError(f'{name}「a」：這條訊號不是來自{NAMES[op]}，沒辦法重建')
            if top_d != top_a:
                raise SpecError(f'{name}「d」：兩個輸入要來自同一個{NAMES[op]}節點')
            if a['dims'] != d['dims']:
                raise SpecError(f'{name}：兩個輸入形狀要相同：{fmt(a)} vs {fmt(d)}')
            if a['norms'] != d['norms']:
                raise SpecError(f'{name}：兩個輸入的正規化狀態不同')
            m, C = a['dims']
            o = {'x': _shape('TC', (idwt_len(m, top_a[2]) if op == 'dwt' else 2 * m, C), a['chain'][:-1], a['norms'])}
        elif t == 'backbone':
            T, C = need_tc()
            L = len_of(x['chain'], pred_len) if p['out'] == 'auto' else p['out']
            o = {'x': _shape('TC', (L, C), x['chain'], x['norms'])}
        elif t == 'transpose':
            if x['kind'] not in ('TC', 'CT'):
                raise SpecError(f'{name}：需要 3 維張量，收到 {fmt(x)}')
            o = {'x': _shape('CT' if x['kind'] == 'TC' else 'TC', x['dims'][::-1], x['chain'], x['norms'])}
        elif t == 'crop':
            T, C = need_tc()
            if p['n'] > T:
                raise SpecError(f'{name}：N={p["n"]} 超過輸入長度 T={T}')
            o = {'x': _shape('TC', (p['n'], C), (), x['norms'])}
        elif t == 'tproj':
            T, C = need_tc()
            o = {'x': _shape('TC', (p['n'], C), (), x['norms'])}
        elif t == 'chsel':
            T, C = need_tc()
            i = p['idx']
            if not -C <= i < C:
                raise SpecError(f'{name}：索引 {i} 超出 0…{C - 1}')
            norms = tuple((nid, (cm[i],)) for nid, cm in x['norms'])
            o = {'x': _shape('TC', (T, 1), x['chain'], norms)}
        elif t == 'patch':
            T, C = need_tc()
            if p['len'] > T:
                raise SpecError(f'{name}：patch 長度 {p["len"]} 大於輸入長度 T={T}')
            o = {'x': _shape('CNL', (C, (T - p['len']) // p['stride'] + 2, p['len']), x['chain'], x['norms'])}
        elif t == 'flathead':
            if x['kind'] != 'CNL':
                raise SpecError(f'{name}：需要 [B, C, N, Lp]（Patch 切塊的輸出），收到 {fmt(x)}')
            H = len_of(x['chain'], pred_len) if p['h'] == 'auto' else p['h']
            o = {'x': _shape('TC', (H, x['dims'][0]), x['chain'], x['norms'])}
        elif t == 'trainer':
            ok = x['kind'] == 'TC' and x['dims'][0] == pred_len and (x['dims'][1] == channels or (ms and x['dims'][1] == 1))
            if not ok:
                raise SpecError(f'{name}：需要 [B, T={pred_len}, C={channels}]{" 或 C=1" if ms else ""}，收到 {fmt(x)}')
            if x['norms']:
                raise SpecError(f'{name}：輸入還在正規化後的尺度，Instance Norm 後面要接反正規化')
            o = {'r': None}
        else:  # pragma: no cover - clean() only lets known types through
            raise SpecError(f'不認得的節點類型：{t}')
        out[n['id']] = o
    return out


def check(spec, seq_len, channels, pred_lens, ms=False):
    """infer() for every pred_len of a job; the message names the pred_len that fails."""
    for pl in pred_lens:
        try:
            infer(spec, seq_len, channels, pl, ms)
        except SpecError as e:
            raise SpecError(f'pred_len={pl}：{e}' if len(pred_lens) > 1 else str(e))


def _sig(spec):
    """Structure of the spec as a string (node types and ports), for template matching."""
    by = {n['id']: n for n in spec['nodes']}

    def s(nid, port):
        n = by[nid]
        head = n['type'] + ('.' + port if n['type'] in ('dwt', 'cnn') else '')
        args = ','.join(s(*n['in'][p]) for p in INS[n['type']])
        return f'{head}({args})' if args else head

    trainer = spec['nodes'][-1]
    return s(*trainer['in']['x'])


def standard(spec):
    """Match the spec against the fixed wrappers run.py already has.

    Returns {'variant', 'backbone', 'd_model', 'e_layers', 'wavelet', 'cnn_kernel', 'cnn_freeze'} or None when
    the graph needs models/Graph.py.
    """
    nodes = spec['nodes']
    bbs = [n['p'] for n in nodes if n['type'] == 'backbone']
    if any(b['out'] != 'auto' for b in bbs) or len({(b['model'], b['d_model'], b['e_layers']) for b in bbs}) != 1:
        return None
    sig, count = _sig(spec), len(nodes)
    res = dict(backbone=bbs[0]['model'], d_model=bbs[0]['d_model'], e_layers=bbs[0]['e_layers'],
               wavelet='db2', cnn_kernel=4, cnn_freeze=False)
    if sig == 'backbone(dataset)' and count == 3:
        return dict(res, variant='base')
    if sig == 'denorm(backbone(norm(dataset)))' and count == 5:
        return dict(res, variant='norm')
    for op, inv in (('dwt', 'idwt'), ('cnn', 'icnn')):
        for normed in (True, False):
            src = 'norm(dataset)' if normed else 'dataset'
            core = f'{inv}(backbone({op}.a({src})),backbone({op}.d({src})))'
            want = f'denorm({core})' if normed else core
            if sig != want or count != (8 if normed else 6):
                continue
            p = next(n['p'] for n in nodes if n['type'] == op)
            if op == 'dwt':
                return dict(res, variant='dwt' if normed else 'dwt_nonorm', wavelet=p['wavelet'])
            if not normed:
                return None  # no CNN variant without normalisation
            return dict(res, variant='cnn' if p['init'] == 'db2' else 'cnn_rand', cnn_kernel=p['kernel'], cnn_freeze=p['freeze'])
    return None


def load(path):
    with open(path, encoding='utf-8') as f:
        spec = json.load(f)
    if not isinstance(spec, dict) or spec.get('version') != SPEC_VERSION:
        raise SpecError(f'{path}：不是第 {SPEC_VERSION} 版的圖形規格')
    # re-check: the file may have been edited by hand
    return clean({'nodes': [{'id': n['id'], 'type': n['type'], 'p': n['p']} for n in spec['nodes']],
                  'edges': [{'a': src, 'ap': sp, 'b': n['id'], 'bp': port}
                            for n in spec['nodes'] for port, (src, sp) in n['in'].items()]})
