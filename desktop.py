"""DAIS as a Windows app: the server runs inside, shown in its own window."""
import os
import socket
import threading
import time
from pathlib import Path

import uvicorn
import webview

data = Path(os.getenv("APPDATA", Path.home())) / "DAIS"
data.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DAIS_ROUTER", str(data / "router.joblib"))  # set before importing main

from main import app  # noqa: E402

if os.name == "nt":  # one window only, so two copies never overwrite each other's chats
    import ctypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    lock = kernel32.CreateMutexW(None, False, "DAIS-single-instance")
    if ctypes.get_last_error() == 183:  # already exists
        ctypes.windll.user32.MessageBoxW(None, "DAIS is already open.", "DAIS", 0x40)
        raise SystemExit

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
# log_config=None: a windowed exe has no console to log to
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None))
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
while not server.started and thread.is_alive():
    time.sleep(0.05)
window = webview.create_window("DAIS", f"http://127.0.0.1:{port}", width=1000, height=700, min_size=(640, 480))


def set_icon():
    try:
        from System.Drawing import Icon  # provided by pythonnet on Windows
        window.native.Icon = Icon(str(Path(__file__).parent / "static" / "logo.ico"))
    except Exception:
        pass  # cosmetic only


window.events.shown += set_icon
webview.start()
server.should_exit = True
