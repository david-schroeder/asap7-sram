import pytest

from asap7_sram import config
from asap7_sram.sim import models

needs_klayout = pytest.mark.skipif(config.find_tool("klayout") is None, reason="klayout binary not found")
needs_pdk = pytest.mark.skipif(not config.STDCELL.exists(), reason="ASAP7 files not found, set ASAP7_ROOT")
needs_sim = pytest.mark.skipif(not models.available(), reason="run `asram fetch-models` first")
