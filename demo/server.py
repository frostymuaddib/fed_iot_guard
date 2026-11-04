"""
Web server of the federated learning demo (Python standard library only).

    .venv/bin/python demo/server.py [--port 8000]

then open http://localhost:8000 in a browser.
"""
import json
import mimetypes
import os
import queue
import threading
import time
import traceback
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import runner

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')


class Hub:
    """Holds the state of the demo and broadcasts events to all connected browsers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.subscribers = []
        self.history = []  # events of the current run, replayed to browsers that connect late (or reload the page)
        self.data = None
        self.data_status = 'loading'
        self.control = None
        self.thread = None
        self.run_id = 0
        self.server_id = str(int(time.time()))
        self.model_holder = {}  # latest global model of the current run, for the "try the model" step

    def emit(self, kind, **payload):
        event = {'type': kind, 'run_key': '{}-{}'.format(self.server_id, self.run_id), **payload}
        with self.lock:
            if kind not in ('train_progress',):
                self.history.append(event)
            for q in self.subscribers:
                q.put(event)

    def subscribe(self):
        q = queue.Queue()
        with self.lock:
            for event in self.history:
                q.put(event)
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def status(self):
        running = self.thread is not None and self.thread.is_alive()
        return {'data': self.data_status, 'running': running,
                'paused': bool(running and self.control and self.control.paused),
                'speed': self.control.speed if self.control else 1.0,
                'has_model': self.model_holder.get('model') is not None,
                'devices': runner.all_devices}

    def load_data(self):
        try:
            self.data = runner.load_demo_data(lambda msg: self.emit('log', text=msg))
            self.data_status = 'ready'
        except Exception as e:  # noqa
            traceback.print_exc()
            self.data_status = 'error: {}'.format(e)
        self.emit('status', **self.status())

    def start(self, cfg):
        if self.data is None:
            raise RuntimeError('Data not loaded yet')
        self.stop()
        with self.lock:
            self.run_id += 1
            self.history = []
        self.control = runner.Control(speed=float(cfg.get('speed', 1.0)))
        control = self.control
        self.model_holder = {}  # a new run starts from an untrained model
        holder = self.model_holder

        def target():
            self.emit('run_start', config=cfg)
            try:
                runner.run_federation(self.data, cfg, self.emit, control, model_holder=holder)
            except runner.StopRun:
                self.emit('stopped')
            except Exception as e:  # noqa
                traceback.print_exc()
                self.emit('error', text=str(e))
            # this thread is still alive here, so status() would still say "running": report the end explicitly
            self.emit('status', **{**self.status(), 'running': False, 'paused': False})

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def stop(self):
        if self.control is not None:
            self.control.stop()
        if self.thread is not None:
            self.thread.join(timeout=5)


hub = Hub()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path == '/api/status':
            return self._json(hub.status())
        if path == '/api/events':
            return self._events()
        if path == '/':
            path = '/index.html'
        file_path = os.path.normpath(os.path.join(STATIC_DIR, path.lstrip('/')))
        if not file_path.startswith(STATIC_DIR) or not os.path.isfile(file_path):
            self.send_error(404)
            return
        with open(file_path, 'rb') as f:
            body = f.read()
        self.send_response(200)
        self.send_header('Content-Type', (mimetypes.guess_type(file_path)[0] or 'application/octet-stream') + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        body = json.loads(self.rfile.read(length) or b'{}')
        path = self.path
        try:
            if path == '/api/predict':
                n = max(1, min(6, int(body.get('n_each', 4))))
                return self._json(runner.predict_samples(hub.model_holder, n_benign=n, n_attack=n))
            if path == '/api/start':
                hub.start(body)
            elif path == '/api/pause' and hub.control:
                hub.control.pause()
            elif path == '/api/resume' and hub.control:
                hub.control.resume()
            elif path == '/api/stop':
                hub.stop()
            elif path == '/api/speed' and hub.control:
                hub.control.speed = float(body['speed'])
            else:
                return self._json({'error': 'unknown endpoint'}, 404)
        except Exception as e:  # noqa
            return self._json({'error': str(e)}, 400)
        hub.emit('status', **hub.status())
        return self._json(hub.status())

    def _events(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'keep-alive')
        self.end_headers()
        q = hub.subscribe()
        try:
            self.wfile.write(('data: ' + json.dumps({'type': 'status', **hub.status()}) + '\n\n').encode())
            self.wfile.flush()
            while True:
                try:
                    event = q.get(timeout=15)
                    self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
                except queue.Empty:
                    self.wfile.write(b': keep-alive\n\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            hub.unsubscribe(q)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    threading.Thread(target=hub.load_data, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print('Demo running at http://{}:{}  (Ctrl+C to stop)'.format(args.host, args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
