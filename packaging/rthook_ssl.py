"""PyInstaller runtime hook: make Codex-patched Python ssl.SSLContext work when frozen.

The Codex Python runtime patches stdlib ssl.py to load `codex-rejected-cas.pem`
relative to `ssl.__file__`, which points inside `base_library.zip` in frozen
builds. Redirect that lookup to the extracted file bundled in `sys._MEIPASS`.
"""
import os
import ssl
import sys

if getattr(sys, "frozen", False):
    _bundled = os.path.join(getattr(sys, "_MEIPASS", ""), "codex-rejected-cas.pem")
    if os.path.isfile(_bundled):
        _orig_new = ssl.SSLContext.__new__

        def _frozen_ssl_new(cls, protocol=None, *args, **kwargs):
            try:
                return _orig_new(cls, protocol, *args, **kwargs)
            except FileNotFoundError:
                if protocol is None:
                    protocol = ssl.PROTOCOL_TLS
                ctx = ssl._SSLContext.__new__(cls, protocol)
                ssl._SSLContext.load_verify_locations(ctx, cafile=_bundled)
                return ctx

        ssl.SSLContext.__new__ = staticmethod(_frozen_ssl_new)
