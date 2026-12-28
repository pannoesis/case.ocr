"""A helper process and what it answers, line by line, with a time limit on every answer."""

import json
import os
import queue
import subprocess
import sys
import threading

from config import SERVER


class Gone(Exception):
    """The helper ended, or took too long and was ended."""


class Helper:
    def __init__(self, script, *args, env=None):
        self.p = subprocess.Popen(
            [sys.executable, "-B", str(SERVER / script), *map(str, args)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={**os.environ, **(env or {})},
            start_new_session=True,
        )
        self.q = queue.Queue()
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for l in self.p.stdout:
            try:
                self.q.put(json.loads(l))
            except ValueError:
                pass
        self.q.put(None)

    def ask(self, **k):
        try:
            self.p.stdin.write(json.dumps(k).encode() + b"\n")
            self.p.stdin.flush()
        except OSError:
            raise Gone("ended")

    def take(self, seconds):
        try:
            a = self.q.get(timeout=seconds)
        except queue.Empty:
            self.end()
            raise Gone("too slow")
        if a is None:
            self.end()
            raise Gone("ended")
        return a

    def end(self):
        """Ends it and whatever it started."""
        try:
            os.killpg(self.p.pid, 9)
        except OSError:
            pass
        self.p.wait()
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass
