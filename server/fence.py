"""A fence round a helper process: from here on it can read only what it needs, write only where it must, and open no network connection.

Files come from strangers, and the libraries that open them are large. If one of those files ever takes a helper over, it still cannot
read another person's paper or send anything away. This is Landlock, part of Linux since 5.13 (network since 6.7); it needs no rights.
On a system without it `close` returns 0 and the app works as before.
"""

import ctypes
import importlib.util
import os
import sys

READ = 1 << 0 | 1 << 2 | 1 << 3  # run, read a file, list a folder
WRITE = READ | 1 << 1 | sum(1 << i for i in range(4, 15))  # and write, make, move, remove, cut short
FILE = 1 << 0 | 1 << 1 | 1 << 2 | 1 << 14  # the part of these that means something for a file
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OURS = [
    os.path.join(APP, d) for d in ("reader", "samples", "tests")
]  # nothing private: the same as in the public repository
SYSTEM = ("/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys", "/dev/null", "/dev/urandom", "/dev/zero")


def close(read, write):
    """Closes the fence round this process. The version of the kernel's fence, 0 where there is none."""
    libc = ctypes.CDLL(None, use_errno=True)
    call = lambda n, *a: libc.syscall(ctypes.c_long(n), *a)
    version = call(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if version < 3:
        return 0
    rules = (ctypes.c_uint64 * 2)(WRITE, 3 if version >= 4 else 0)
    fd = call(444, ctypes.byref(rules), ctypes.c_size_t(16 if version >= 4 else 8), ctypes.c_uint32(0))
    if fd < 0:
        return 0

    def allow(path, rights):
        try:
            at = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        if not os.path.isdir(path):
            rights &= FILE
        rule = (ctypes.c_char * 12).from_buffer_copy(rights.to_bytes(8, sys.byteorder) + at.to_bytes(4, sys.byteorder))
        bad = call(445, ctypes.c_int(fd), ctypes.c_int(1), ctypes.byref(rule), ctypes.c_uint32(0))
        os.close(at)
        if bad:
            raise OSError(ctypes.get_errno(), "the fence could not be built")

    engine = importlib.util.find_spec("indra_ocr")  # it may be installed from a folder of its own
    for p in {
        *SYSTEM,
        *OURS,
        *(engine.submodule_search_locations if engine else ()),
        sys.prefix,
        sys.base_prefix,
        *filter(None, sys.path),
        *map(str, read),
    }:
        allow(p, READ)
    allow("/dev/null", READ | 1 << 1)
    for p in write:
        allow(str(p), WRITE)
    if libc.prctl(38, 1, 0, 0, 0) or call(446, ctypes.c_int(fd), ctypes.c_uint32(0)):
        raise OSError(ctypes.get_errno(), "the fence could not be closed")
    os.close(fd)
    return version


def models(folder):
    """The folder of models, and the folders its links lead to."""
    return (
        {folder, *(os.path.dirname(os.path.realpath(e.path)) for e in os.scandir(folder))}
        if os.path.isdir(folder)
        else {folder}
    )
