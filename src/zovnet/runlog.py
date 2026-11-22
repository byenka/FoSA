"""Progress bars and a log file for every script (long server runs in tmux).

    from zovnet.runlog import progress, run_main
    for x in progress(items, desc="graphs"): ...      # or progress(as_completed(futs), total=len(futs), ...)
    if __name__ == "__main__":
        run_main(main, "build_graphs")                # log file + status ok / FAILED / INTERRUPTED

start_log
  * copies everything the script prints (stdout and stderr: messages, warnings, tracebacks) to
    logs/<name>/<YYYYmmdd_HHMMSS>.log (or to log_path), with a header (command, folder, host, GPU, versions) and a
    footer (status ok / FAILED, duration);
  * appends one line per run to logs/INDEX.tsv: start, script, status, duration, log file, command.
progress
  * on a terminal: a tqdm bar (percent, count, rate, elapsed, ETA); the log file gets one line per 5 %;
  * not a terminal (nohup, redirected output): only the 5 % lines, so log files stay readable.
ZOVNET_LOG_DIR overrides the log folder.
"""

from __future__ import annotations

import atexit
import os
import platform
import shlex
import socket
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_STATE = {"file": None, "t0": None, "status": "ok", "path": None, "name": None}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(s: float) -> str:
    s = int(max(s, 0))
    h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}h{m:02d}m{sec:02d}s" if h else f"{m}m{sec:02d}s" if m else f"{sec}s"


class _Tee:
    """Writes to the terminal stream and to the log file. Carriage-return updates (bars of other libraries) are
    kept out of the file."""

    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        if "\r" not in s:
            self.f.write(s)
            self.f.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.f.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()

    def __getattr__(self, k):
        return getattr(self.stream, k)


def _environment():
    lines = [f"host      {socket.gethostname()}  ({platform.platform()})",
             f"python    {sys.version.split()[0]}  ({sys.executable})"]
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        lines.append(f"torch     {torch.__version__}  cuda={torch.version.cuda}  gpu={gpu}")
    except Exception:
        pass
    try:
        import numpy

        lines.append(f"numpy     {numpy.__version__}")
    except Exception:
        pass
    return lines


def start_log(name: str, log_path: str | None = None) -> str:
    """Start logging this process. Returns the log file path. Safe to call once per process."""
    if _STATE["file"] is not None:
        return _STATE["path"]
    if any(a in ("-h", "--help") for a in sys.argv[1:]):     # a help call is not a run: no log, no index line
        return None
    log_dir = os.environ.get("ZOVNET_LOG_DIR", os.path.join(ROOT, "logs"))
    if log_path is None:
        log_path = os.path.join(log_dir, name, time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}.log")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    f = open(log_path, "a", encoding="utf-8")
    _STATE.update(file=f, t0=time.time(), path=log_path, name=name, log_dir=log_dir)
    cmd = " ".join(shlex.quote(a) for a in [os.path.basename(sys.executable)] + sys.argv)
    _STATE["cmd"] = cmd
    head = ["=" * 100, f"START     {_now()}   {name}", f"command   {cmd}", f"folder    {os.getcwd()}",
            *_environment(), f"log       {log_path}", "=" * 100]
    f.write("\n".join(head) + "\n")
    f.flush()
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"[log] {os.path.relpath(log_path, os.getcwd()) if log_path.startswith(os.getcwd()) else log_path}",
          flush=True)
    atexit.register(_finish)                                   # tracebacks reach the file through the tee
    return log_path


def run_main(main_fn, name: str | None = None, log_path: str | None = None):
    """Run a script's main() with a log file and a correct final status (SystemExit("ABORT ...") and Ctrl-C do not
    pass through sys.excepthook). name=None: main_fn calls start_log itself (e.g. train.py, whose log lives in
    the run folder)."""
    if name:
        start_log(name, log_path)
    try:
        main_fn()
    except SystemExit as e:
        if e.code not in (0, None):
            set_status(f"FAILED (exit {e.code if isinstance(e.code, int) else 1})")
        raise
    except KeyboardInterrupt:
        set_status("INTERRUPTED")
        raise
    except BaseException:
        set_status("FAILED")
        raise


def _finish():
    f = _STATE["file"]
    if f is None:
        return
    status = _STATE["status"]
    dur = time.time() - _STATE["t0"]
    try:
        f.write("=" * 100 + f"\nEND       {_now()}   status={status}   duration={fmt_dur(dur)}\n")
        f.close()
    except Exception:
        pass
    _STATE["file"] = None
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    index = os.path.join(_STATE["log_dir"], "INDEX.tsv")
    try:
        os.makedirs(_STATE["log_dir"], exist_ok=True)          # not created yet when log_path was given
        new = not os.path.exists(index)
        with open(index, "a", encoding="utf-8") as g:
            if new:
                g.write("start\tscript\tstatus\tduration\tlog\tcommand\n")
            g.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(_STATE['t0']))}\t{_STATE['name']}\t"
                    f"{status}\t{fmt_dur(dur)}\t{os.path.abspath(_STATE['path'])}\t{_STATE['cmd']}\n")
    except Exception as e:                                     # never hide it: the index is how runs are found
        print(f"[log] WARNING: could not append to {index}: {e}", file=sys.stderr)


def set_status(status: str):
    """Mark the run, e.g. set_status('FAILED (3 errors)') when a script ends normally but with errors."""
    _STATE["status"] = status


def _to_file(line: str):
    f = _STATE["file"]
    if f is not None:
        f.write(line + "\n")
        f.flush()


def progress(iterable, total: int | None = None, desc: str = "", unit: str = "it", every: float = 5.0):
    """Iterate with a progress bar (terminal) and a line per `every` percent (log file, or the only output when not
    on a terminal)."""
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None
    tty = sys.__stderr__ is not None and sys.__stderr__.isatty()
    bar = None
    if tty:
        try:
            from tqdm import tqdm

            bar = tqdm(total=total, desc=desc, unit=unit, file=sys.__stderr__, dynamic_ncols=True,
                       mininterval=0.5, smoothing=0.05)
        except ImportError:
            bar = None
    t0, next_pct, n = time.time(), every, 0
    try:
        for x in iterable:
            yield x
            n += 1
            if bar is not None:
                bar.update(1)
            if total:
                pct = 100.0 * n / total
                if pct >= next_pct or n == total:
                    el = time.time() - t0
                    eta = el / n * (total - n)
                    line = (f"[{_now()}] {desc} {pct:5.1f}% ({n}/{total} {unit}) elapsed {fmt_dur(el)} "
                            f"ETA {fmt_dur(eta)}")
                    if bar is None:
                        print(line, flush=True)
                    else:
                        _to_file(line)
                    while next_pct <= pct:
                        next_pct += every
    finally:
        if bar is not None:
            bar.close()
