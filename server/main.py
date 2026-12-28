"""The app: one process that serves, a helper that reads, and short-lived helpers that open files and make downloads."""

import fcntl
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    os.umask(0o077)
    from config import KEEP, PORT, PUBLIC

    KEEP.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = open(KEEP / "running", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("It is running already.")
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    import doors
    import store
    import web

    def stop(*_):
        """Every file is written beside and moved, so there is nothing to finish; the page in work is read again at the next start."""
        e = P.eye
        if e:
            try:
                os.killpg(e.p.pid, 9)
            except OSError:
                pass
        os._exit(0)

    D = doors.Doors()
    P = store.Papers()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    S = web.Server(P, D)
    store.log(f"open at http://127.0.0.1:{PORT} and, through the tunnel, https://{PUBLIC}")
    S.serve_forever()


if __name__ == "__main__":
    main()
