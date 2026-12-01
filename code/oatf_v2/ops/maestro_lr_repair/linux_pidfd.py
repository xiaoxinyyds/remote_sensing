"""Anchor Linux supervision signals to an open process descriptor."""
import ctypes
import os
import platform
import signal


def syscall(number, *args):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Wrappers unavailable and syscall table only verified for Linux x86_64")
    # Linux x86_64 asm/unistd_64.h (424 pidfd_send_signal, 434 pidfd_open).
    entry = ctypes.CDLL(None, use_errno=True).syscall
    entry.restype = ctypes.c_long
    result = entry(ctypes.c_long(number), *args)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def open_pidfd(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def terminate_pidfd(fd):
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    else:
        syscall(424, ctypes.c_int(fd), ctypes.c_int(signal.SIGTERM), ctypes.c_void_p(), ctypes.c_uint(0))
