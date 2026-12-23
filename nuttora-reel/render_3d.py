import os, sys, threading, subprocess, time, urllib.parse, mimetypes
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

ROOT = r'c:\Users\logit\Downloads\Dhana\nuttora-reel'
RENDERS = os.path.join(ROOT, 'assets', 'renders')
os.makedirs(RENDERS, exist_ok=True)
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

def run_mode(mode, w=1080, h=1920, fps=30, dur=4.0, test_t=None):
    done_evt = threading.Event()
    err_msg = [None]
    count = [0]

    os.makedirs(os.path.join(RENDERS, mode), exist_ok=True)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=ROOT, **kwargs)
        def log_message(self, fmt, *args):
            pass
        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)
            n = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(n) if n > 0 else b''
            if u.path in ('/save', '/save_json'):
                name = qs['name'][0]
                fp = os.path.join(RENDERS, name.replace('/', os.sep))
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                with open(fp, 'wb') as f:
                    f.write(body)
                count[0] += 1
                self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
            elif u.path == '/done':
                if 'err' in qs:
                    err_msg[0] = qs['err'][0]
                self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
                done_evt.set()
            else:
                self.send_response(404); self.end_headers()

    srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    url = f'http://127.0.0.1:{port}/studio3d.html?mode={mode}&w={w}&h={h}&fps={fps}&dur={dur}&save=1'
    if test_t is not None:
        url += f'&test_t={test_t}'

    t0 = time.time()
    print(f'[3D:{mode}] launching Chrome {w}x{h} dur={dur}s fps={fps} ...', flush=True)
    prof = os.path.join(ROOT, 'assets', 'debug', f'chrome_prof_{mode}')
    os.makedirs(prof, exist_ok=True)
    proc = subprocess.Popen([
        CHROME,
        '--headless=new',
        '--disable-gpu-sandbox',
        '--use-gl=angle',
        '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader',
        '--ignore-gpu-blocklist',
        '--no-first-run',
        '--disable-extensions',
        f'--user-data-dir={prof}',
        f'--window-size={w},{h}',
        url
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ok = done_evt.wait(timeout=360)
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try: proc.kill()
        except Exception: pass
    srv.shutdown()
    dt = time.time() - t0
    assert ok and not err_msg[0], f'3D render {mode} failed: ok={ok} err={err_msg[0]}'
    print(f'[3D:{mode}] DONE {count[0]} files in {dt:.1f}s ({count[0]/max(0.1,dt):.2f} f/s)', flush=True)

if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'test'
    if arg == 'test':
        run_mode('turntable', w=1080, h=1920, test_t=0.0)
        run_mode('exploded',  w=1080, h=1920, test_t=2.5)
        run_mode('lineup',    w=1080, h=1920, test_t=2.0)
        run_mode('launch_hero', w=1080, h=1920, test_t=1.5)
    elif arg == 'full':
        run_mode('turntable',   w=1080, h=1920, fps=30, dur=4.0)
        run_mode('exploded',    w=1080, h=1920, fps=30, dur=5.5)
        run_mode('lineup',      w=1080, h=1920, fps=30, dur=5.4)
        run_mode('launch_hero', w=1080, h=1920, fps=30, dur=5.0)
    else:
        run_mode(arg, w=1080, h=1920, fps=30, dur=float(sys.argv[2]))
