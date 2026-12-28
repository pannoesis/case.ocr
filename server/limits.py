"""What a helper process may take. Files from outside are opened only in helpers, so a broken or hostile one ends the helper and not the app."""

import ctypes
import os
import resource
import signal


def bound(gigabytes, nice):
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # goes when the app goes
    except (OSError, AttributeError):
        pass
    os.umask(0o077)
    os.nice(max(0, nice - os.nice(0)))
    try:
        open("/proc/self/oom_score_adj", "w").write("600")  # short of memory, the machine takes this one first
    except OSError:
        pass
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (400 << 20, 400 << 20))
    if gigabytes:
        more(gigabytes)


def more(gigabytes):
    """This much on top of what is in use now."""
    now = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
    n = now + int(gigabytes * (1 << 30))
    resource.setrlimit(resource.RLIMIT_AS, (n, n))


def memory():
    """(now, most so far) in MB."""
    s = dict(l.split(":", 1) for l in open("/proc/self/status") if ":" in l)
    return tuple(int(s[k].split()[0]) // 1024 for k in ("VmRSS", "VmHWM"))


def where(e):
    """An error for the log: its kind and its place, never its words, for they may be a paper's."""
    t, at = e.__traceback__, []
    while t:
        at.append(f"{os.path.basename(t.tb_frame.f_code.co_filename)}:{t.tb_lineno}")
        t = t.tb_next
    return f"{type(e).__name__} at {' '.join(at[-4:])}"
