"""A helper that a file has taken over: what it can still reach."""

from base import *

TRY = r"""
import os, socket, sys
sys.path.insert(0, sys.argv[1]); import fence
mine, other = sys.argv[2:]
if not fence.close([], [mine]): print("no fence here"); sys.exit()
def can(f):
    try: f(); return True
    except OSError: return False
def out():
    s = socket.socket(); s.settimeout(2); s.connect(("127.0.0.1", int(open(mine + "/port").read())))
print(dict(own=can(lambda: open(mine + "/new", "w").write("x")), read=can(lambda: open(other + "/secret").read()), listing=can(lambda: os.listdir(other)),
  write=can(lambda: open(other + "/secret", "w")), home=can(lambda: os.listdir(os.path.expanduser("~"))), net=can(out), child=os.system("cat " + other + "/secret 2>/dev/null") == 0))
"""


def t_only_its_own_folder_and_no_line_out():
    d = Path(tempfile.mkdtemp())
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    for n in ("mine", "other"):
        (d / n).mkdir()
    (d / "other" / "secret").write_text("s")
    (d / "mine" / "port").write_text(str(s.getsockname()[1]))
    r = subprocess.run(
        [sys.executable, "-c", TRY, str(APP / "server"), str(d / "mine"), str(d / "other")],
        capture_output=True,
        text=True,
    )
    if "no fence" in r.stdout:
        return print("      this system has no Landlock")
    got = eval(r.stdout.replace("s{", "{"))
    assert got.pop("own") and not any(got.values()), (got, r.stderr)
    shutil.rmtree(d)


bad = tests(globals())
sys.exit(bad)
