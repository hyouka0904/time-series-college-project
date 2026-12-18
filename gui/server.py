"""Local web GUI: node editor + experiment scheduler for the DWT/CNN study.

  python gui/server.py                 # http://127.0.0.1:8765
  python gui/server.py --fake          # simulated runs (no torch, no datasets needed)

Binds to 127.0.0.1 by default. It starts training processes, so do not expose it to a network.
"""
import argparse
import json
import os
import re
import shlex
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs  # noqa: E402
from scheduler import Scheduler  # noqa: E402

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
MAX_BODY = 1 << 20
MAX_UPLOAD = 256 << 20   # CSV text sent to /api/datasets
DS_ACTION = re.compile(r'^/api/datasets/([A-Za-z][A-Za-z0-9]{0,31})/delete$')
JOB_ACTION = re.compile(r'^/api/jobs/([0-9a-f]{8})/(pause|resume|delete|retry|move)$')


def make_handler(sched, info):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'tslib-gui'

        def log_message(self, fmt, *args):  # keep the console for the scheduler
            if info.get('verbose'):
                super().log_message(fmt, *args)

        # ---------- helpers ----------
        def _send(self, code, body, ctype='application/json; charset=utf-8'):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _err(self, code, msg):
            self._send(code, {'error': msg})

        def _host_ok(self):
            # refuse DNS-rebinding style requests whose Host is not this machine
            host = (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]')
            return host in info['hosts']

        def _body(self, limit=MAX_BODY):
            if not (self.headers.get('Content-Type') or '').startswith('application/json'):
                raise ValueError('Content-Type 必須是 application/json')
            n = int(self.headers.get('Content-Length') or 0)
            if n > limit:
                raise ValueError('請求太大')
            body = json.loads(self.rfile.read(n) or b'{}')
            if not isinstance(body, dict):
                raise ValueError('請求內容要是 JSON 物件')
            return body

        def _run_of(self, q):
            j = sched.find(q.get('job', [''])[0])
            return j, j['runs'][int(q.get('run', ['0'])[0])]

        # ---------- GET ----------
        def do_GET(self):
            if not self._host_ok():
                return self._err(HTTPStatus.FORBIDDEN, 'bad host')
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ('/', '/index.html'):
                    with open(os.path.join(STATIC, 'index.html'), 'rb') as f:
                        return self._send(200, f.read(), 'text/html; charset=utf-8')
                if u.path == '/api/meta':
                    return self._send(200, {**runs.meta(), 'live': True, 'fake': info['fake'], 'no_gpu': info['no_gpu']})
                if u.path == '/api/state':
                    return self._send(200, sched.snapshot())
                if u.path == '/api/summary':
                    return self._send(200, runs.summary(sched.root))
                if u.path == '/api/compare':
                    a, b = q.get('a', [''])[0], q.get('b', [''])[0]
                    if a not in runs.VARIANTS or (b != 'SNaive' and b not in runs.VARIANTS):
                        raise ValueError(b)
                    return self._send(200, runs.compare(a, b, sched.root))
                if u.path == '/api/log':
                    with sched.lock:
                        _, r = self._run_of(q)
                        path = sched.log_path(r)
                    text = ''
                    if os.path.exists(path):
                        with open(path, encoding='utf-8', errors='replace') as f:
                            text = ''.join(f.readlines()[-200:])
                    return self._send(200, {'text': text})
                if u.path == '/api/forecast':
                    with sched.lock:
                        _, r = self._run_of(q)
                        setting = r.get('setting')
                    if not setting:
                        return self._err(404, '這個 run 還沒有測試結果')
                    return self._send(200, runs.forecast(setting, q.get('i', ['0'])[0], q.get('c', ['0'])[0], sched.root))
                if u.path == '/api/traits':
                    return self._send(200, runs.traits(q.get('ds', [''])[0], os.path.join(sched.state_dir, 'traits')))
                if u.path == '/api/sample':
                    return self._send(200, runs.dataset_sample(q.get('ds', [''])[0], q.get('col', [''])[0],
                                                               q.get('start', ['0'])[0], q.get('n', ['192'])[0], sched.root))
            except (KeyError, IndexError, ValueError):
                return self._err(404, '找不到')
            except FileNotFoundError:
                return self._err(404, '檔案不存在（資料集或結果還沒產生）')
            except Exception as e:  # anything else (a broken CSV in traits, ...): say so instead of dropping the connection
                return self._err(500, f'{type(e).__name__}: {e}')
            self._err(404, 'not found')

        # ---------- POST ----------
        def do_POST(self):
            if not self._host_ok():
                return self._err(HTTPStatus.FORBIDDEN, 'bad host')
            path = urlparse(self.path).path
            try:
                body = self._body(MAX_UPLOAD if path == '/api/datasets' else MAX_BODY)
                if path == '/api/datasets':
                    e = runs.dataset_table.add(body.get('name'), body.get('csv'), body.get('target') or None,
                                               body.get('seq_len') or None)
                    return self._send(201, {'name': body['name'], **e})
                m = DS_ACTION.match(path)
                if m:
                    runs.dataset_table.remove(m[1])
                    return self._send(200, {'ok': True})
                if path == '/api/baselines':
                    names = body.get('datasets')
                    if not isinstance(names, list) or not names or len(names) > 50:
                        raise runs.ConfigError('要給資料集清單')
                    job = sched.add_baselines([str(x) for x in names])
                    return self._send(201, {'id': job['id'], 'runs': len(job['runs'])})
                if path == '/api/slots':
                    sched.set_slots(body.get('gpus'), body.get('per_gpu', 1))
                    return self._send(200, sched.snapshot()['slots'])
                if path == '/api/preview':
                    rs = runs.build_runs(runs.normalize(body.get('cfg')), info['no_gpu'], sched.graph_dir)
                    return self._send(200, {'runs': [{'mid': r['mid'], 'cmd': 'python ' + shlex.join(r['argv'])} for r in rs]})
                if path == '/api/jobs':
                    job = sched.add_job(body.get('name'), body.get('graph'), body.get('cfg'))
                    return self._send(201, {'id': job['id'], 'runs': len(job['runs'])})
                m = JOB_ACTION.match(path)
                if m:
                    jid, act = m.groups()
                    if act in ('pause', 'resume'):
                        sched.pause_job(jid, act == 'pause')
                    elif act == 'delete':
                        sched.delete_job(jid)
                    elif act == 'retry':
                        sched.retry_job(jid)
                    else:
                        sched.move_job(jid, body.get('to', 0))
                    return self._send(200, {'ok': True})
            except (runs.ConfigError, runs.dataset_table.DatasetError) as e:
                return self._err(400, str(e))
            except KeyError:
                return self._err(404, '找不到這個實驗')
            except (ValueError, TypeError, json.JSONDecodeError) as e:  # TypeError: a field of the wrong type
                return self._err(400, str(e))
            except Exception as e:
                return self._err(500, f'{type(e).__name__}: {e}')
            self._err(404, 'not found')

    return Handler


def gpu_count():
    """Visible CUDA devices (respects CUDA_VISIBLE_DEVICES); 0 without torch or CUDA."""
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        return 0


def has_gpu():
    return gpu_count() > 0


def serve(host='127.0.0.1', port=8765, state_dir=None, fake=False, no_gpu=None, fake_delay=0.3, autostart=True,
          gpus=None, per_gpu=None):
    """Start the server in a background thread; returns (httpd, scheduler).

    gpus / per_gpu override the saved slot setting; without either, a new state folder uses every visible GPU.
    """
    state_dir = state_dir or os.path.join(runs.ROOT, 'gui_state')
    n = 0 if fake else gpu_count()
    if no_gpu is None:
        no_gpu = not fake and n == 0
    sched = Scheduler(state_dir, no_gpu=no_gpu, fake=fake, fake_delay=fake_delay, autostart=autostart, gpus=gpus,
                      per_gpu=per_gpu, default_gpus=range(n))
    hosts = {'127.0.0.1', 'localhost', '::1', host}
    httpd = ThreadingHTTPServer((host, port), make_handler(sched, {'fake': fake, 'no_gpu': no_gpu, 'hosts': hosts}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, sched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--state_dir', help='queue and logs (default: <repo>/gui_state)')
    ap.add_argument('--fake', action='store_true', help='simulate runs instead of starting run.py')
    ap.add_argument('--no_gpu', action='store_true', help='add --no_use_gpu to every run (automatic without CUDA)')
    ap.add_argument('--gpus', help='GPUs to run on, e.g. 0,1 (default: the saved setting, else every visible GPU)')
    ap.add_argument('--per_gpu', type=int, help='runs at the same time on each GPU (or CPU processes without GPUs)')
    ap.add_argument('--open', action='store_true', help='open the page in a browser')
    a = ap.parse_args()
    gpus = None if a.gpus is None else [int(g) for g in a.gpus.replace(',', ' ').split()]
    try:
        httpd, sched = serve(a.host, a.port, a.state_dir, a.fake, True if a.no_gpu else None, gpus=gpus, per_gpu=a.per_gpu)
    except ValueError as e:  # e.g. --gpus on a machine without CUDA
        raise SystemExit(f'error: {e}')
    url = f'http://{"127.0.0.1" if a.host in ("0.0.0.0", "::") else a.host}:{httpd.server_address[1]}/'
    print(f'GUI: {url}' + ('  (simulated runs)' if a.fake else '') + ('  (CPU)' if sched.no_gpu and not a.fake else '')
          + f'  slots: {", ".join(sched.slot_name(i) for i in range(len(sched.slots)))}')
    if a.open:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print('stopping: the current run goes back to waiting')
        sched.stop()
        httpd.shutdown()


if __name__ == '__main__':
    main()
