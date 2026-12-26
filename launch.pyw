"""Installed app entry point. pythonw has no console, so show startup errors in a box."""
import ctypes
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
try:
    import desktop  # noqa: F401
except Exception:
    log = Path(os.getenv("APPDATA", Path.home())) / "DAIS" / "error.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(traceback.format_exc())
    ctypes.windll.user32.MessageBoxW(None, f"DAIS could not start. Details: {log}", "DAIS", 0x10)
