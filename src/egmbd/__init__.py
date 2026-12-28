"""Experiments with EventGPT on MBD-mini.

Upstream EventGPT reads two environment variables when it is imported: MBD_ROOT (extracted tables) and MBD_OUT
(token streams). They are set here, so that every module of this package finds the same files.
BFM_STREAM selects the token stream: "trx" (transactions only, the default) or "aligned" (transactions and location).
"""

import os

from . import paths

os.environ.setdefault("MBD_ROOT", str(paths.TABLES))
os.environ.setdefault("MBD_OUT", str(paths.DATA / f"tokens_{os.environ.get('BFM_STREAM', 'trx')}"))
