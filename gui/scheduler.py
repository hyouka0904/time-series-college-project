"""Experiment scheduler for the GUI: one run.py process at a time, in job order.

State lives in <state_dir>/jobs.json so a restart keeps the queue; a run that was
in progress when the server stopped goes back to waiting (TSLib cannot resume a run).
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

from runs import (EPOCH_RE, ITER_RE, METRIC_RE, ROOT, SETTING_RE, baseline_runs, build_runs, finished, lookup, normalize,
                  write_spec)

POSIX = os.name == 'posix'
FAKE_RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_run.py')


class Scheduler:
    def __init__(self, state_dir, root=ROOT, no_gpu=False, fake=False, fake_delay=0.3, autostart=True):
        self.root, self.no_gpu, self.fake, self.fake_delay = root, no_gpu, fake, fake_delay
        self.state_dir = state_dir
        self.log_dir = os.path.join(state_dir, 'logs')
        self.graph_dir = os.path.join(state_dir, 'graphs')  # specs for models/Graph.py
        os.makedirs(self.log_dir, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = []
        self.proc = self.cur = None      # running process and (job, run) dicts
        self._stop = threading.Event()
        self._load()
        self.thread = None
        if autostart:
            self.start()

    # ---------- persistence ----------
    @property
    def _state_file(self):
        return os.path.join(self.state_dir, 'jobs.json')

    def _load(self):
        if not os.path.exists(self._state_file):
            return
        with open(self._state_file, encoding='utf-8') as f:
            d = json.load(f)
        self.jobs = d.get('jobs', [])
        for j in self.jobs:
            for r in j['runs']:
                if r['st'] == 'run':
                    self._reset(r)

    def _save(self):
        tmp = self._state_file + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'jobs': self.jobs}, f, ensure_ascii=False)
        os.replace(tmp, self._state_file)

    # ---------- queries ----------
    def snapshot(self):
        with self.lock:
            jobs = [{**j, 'runs': [{k: v for k, v in r.items() if k not in ('argv', 'token')} for r in j['runs']]}
                    for j in self.jobs]
            cur = None
            if self.cur:
                cur = {'job': self.cur[0]['id'], 'run': self.cur[0]['runs'].index(self.cur[1])}
            return {'jobs': jobs, 'current': cur}

    def find(self, job_id):
        for j in self.jobs:
            if j['id'] == job_id:
                return j
        raise KeyError(job_id)

    def log_path(self, run):
        return os.path.join(self.log_dir, run['mid'] + '.log')

    # ---------- commands ----------
    def add_job(self, name, graph, cfg):
        n = normalize(cfg)
        if n['variant'] == 'graph':
            write_spec(n, self.graph_dir)
        runs = build_runs(n, self.no_gpu, self.graph_dir)
        done = finished(self.root)
        for r in runs:
            r.update(st='wait', ep=0, it=0, tl=[], vl=[], mse=None, mae=None, setting=None, err='')
            hit = lookup(r['mid'], done)
            if hit:
                r.update(st='done', setting=hit[0], mse=round(hit[1][0], 4), mae=round(hit[1][1], 4))
        job = {'id': uuid.uuid4().hex[:8], 'name': str(name or '')[:80] or f'{n["ds"]} · {n["backbone"]} · {n["variant"]}',
               'g': graph if isinstance(graph, str) and len(graph) < 500_000 else '',
               'ds': n['ds'], 'seq': n['seq_len'], 'bb': n['backbone'], 'variant': n['variant'],
               'epochs': n['epochs'], 'paused': False, 'runs': runs, 'added': time.time()}
        with self.lock:
            self.jobs.append(job)
            self._save()
        return job

    def add_baselines(self, names):
        """A job that scores Naive / SNaive / Mean (scripts/baselines.py) on each dataset; no training."""
        runs = baseline_runs(names, self.no_gpu)
        for r in runs:
            r.update(st='wait', ep=0, it=0, tl=[], vl=[], mse=None, mae=None, setting=None, err='')
        job = {'id': uuid.uuid4().hex[:8], 'name': '基準：' + '、'.join(names)[:70], 'g': '', 'ds': names[0], 'seq': 0,
               'bb': 'Naive/SNaive/Mean', 'variant': 'baseline', 'epochs': 1, 'paused': False, 'runs': runs,
               'added': time.time()}
        with self.lock:
            self.jobs.append(job)
            self._save()
        return job

    def pause_job(self, job_id, paused=True):
        with self.lock:
            j = self.find(job_id)
            j['paused'] = bool(paused)
            if paused and self.cur and self.cur[0] is j:
                self._kill()
            self._save()

    def delete_job(self, job_id):
        with self.lock:
            j = self.find(job_id)
            if self.cur and self.cur[0] is j:
                self._kill()
            self.jobs.remove(j)
            self._save()

    def move_job(self, job_id, to):
        with self.lock:
            j = self.find(job_id)
            self.jobs.remove(j)
            self.jobs.insert(max(0, min(int(to), len(self.jobs))), j)
            self._save()

    def retry_job(self, job_id):
        with self.lock:
            for r in self.find(job_id)['runs']:
                if r['st'] == 'fail':
                    self._reset(r)
            self._save()

    # ---------- worker ----------
    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()
        with self.lock:
            if self.proc:
                self._kill()
            self._save()

    def _loop(self):
        while not self._stop.is_set():
            self.step()
            self._stop.wait(0.5)

    def step(self):
        """Start the next run if nothing is running. Returns True when one was started."""
        with self.lock:
            if self.proc:
                return False
            nxt = self._next()
            if not nxt:
                return False
            self._launch(*nxt)
            return True

    def _next(self):
        for j in self.jobs:
            if j['paused']:
                continue
            for r in j['runs']:
                if r['st'] == 'wait':
                    return j, r
        return None

    def _launch(self, job, run):
        if self.fake:
            cmd = [sys.executable, '-u', FAKE_RUN, '--model_id', run['mid'], '--epochs', str(job['epochs']),
                   '--delay', str(self.fake_delay)]
        else:
            cmd = [sys.executable] + run['argv']
        self._reset(run)
        token = uuid.uuid4().hex
        run.update(st='run', token=token)
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        log = open(self.log_path(run), 'w', encoding='utf-8')
        log.write('$ ' + ' '.join(cmd[1:]) + '\n')
        proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1, start_new_session=POSIX)
        self.proc, self.cur = proc, (job, run)
        threading.Thread(target=self._read, args=(proc, run, token, log), daemon=True).start()
        self._save()

    def _read(self, proc, run, token, log):
        # `token` ties this reader to one launch: once the run is stopped (and maybe relaunched),
        # output of the old process must not touch it.
        tail = []
        for line in proc.stdout:
            log.write(line)
            log.flush()
            tail = (tail + [line.rstrip()])[-20:]
            with self.lock:
                if run.get('token') == token:
                    self._parse(run, line)
        code = proc.wait()
        log.close()
        with self.lock:
            if self.proc is proc:
                self.proc = self.cur = None
            if run.get('token') != token:
                return
            run['token'] = None
            if code == 0:
                run['st'] = 'done'
                if run['setting'] is None:
                    hit = lookup(run['mid'], finished(self.root))
                    if hit:
                        run['setting'] = hit[0]
            else:
                run['st'], run['err'] = 'fail', f'exit {code}\n' + '\n'.join(tail)
            self._save()

    @staticmethod
    def _parse(run, line):
        m = EPOCH_RE.search(line)
        if m:
            run['ep'] = int(m[1])
            run['tl'].append(float(m[2]))
            run['vl'].append(float(m[3]))
            return
        m = ITER_RE.search(line)
        if m:
            run['it'] = int(m[1])
            return
        m = SETTING_RE.search(line)
        if m:
            run['setting'] = m[1]
            return
        m = METRIC_RE.search(line)
        if m:
            run['mse'], run['mae'] = round(float(m[1]), 4), round(float(m[2]), 4)

    @staticmethod
    def _reset(run):
        run.update(st='wait', ep=0, it=0, tl=[], vl=[], mse=None, mae=None, setting=None, err='', token=None)

    def _signal(self, sig):
        try:
            if POSIX:
                os.killpg(self.proc.pid, sig)
            else:
                self.proc.terminate()
        except ProcessLookupError:
            pass

    def _kill(self):
        """Stop the current run; it goes back to waiting and restarts from scratch later."""
        proc, (_, run) = self.proc, self.cur
        self._signal(signal.SIGTERM)
        self._reset(run)
        self.proc = self.cur = None
        threading.Thread(target=self._reap, args=(proc,), daemon=True).start()

    @staticmethod
    def _reap(proc):
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
