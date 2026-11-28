"""Run PaddleOCR-VL-1.5 with the authors' OCR prompt on a loopback-only server."""

import atexit
import base64
import json
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request


def load(directory, threads):
    package = directory.parents[1] / 'packages/llama-b12816'
    executable = next(package.rglob('llama-server.exe'), None) or shutil.which('llama-server')
    if executable is None:
        raise FileNotFoundError('Install llama-server b12816 in the benchmark folder or on PATH')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    log = (directory / 'inference.log').open('wb')
    command = [str(executable), '-m', str(directory / 'PaddleOCR-VL-1.5.gguf'),
               '--mmproj', str(directory / 'PaddleOCR-VL-1.5-mmproj.gguf'),
               '--host', '127.0.0.1', '--port', str(port), '-t', str(threads),
               '-c', '4096', '-np', '1', '--temp', '0', '--offline', '--no-warmup']
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def close():
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        log.close()

    atexit.register(close)
    client = build_opener(ProxyHandler({}))
    base = f'http://127.0.0.1:{port}'
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f'Local llama.cpp exited with {server.returncode}. See {log.name}')
        try:
            with client.open(base + '/health', timeout=3) as response:
                if json.load(response).get('status') == 'ok':
                    break
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    else:
        raise TimeoutError('Local PaddleOCR-VL server did not become ready')

    def predict(path):
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}},
                   {'type': 'text', 'text': 'OCR:'}]
        payload = {'messages': [{'role': 'user', 'content': content}],
                   'temperature': 0, 'seed': 42, 'max_tokens': 512, 'stream': False}
        request = Request(base + '/v1/chat/completions', data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with client.open(request, timeout=600) as response:
            answer = json.load(response)
        choice = answer['choices'][0]
        return choice['message']['content'], {'finish_reason': choice['finish_reason'],
                                              'generated_tokens': answer['usage']['completion_tokens']}

    return predict
