"""Make the ASAP7 transistor models usable in ngspice.

The PDK ships HSPICE level 72 cards for BSIM-CMG 107. ngspice has no built-in BSIM-CMG, so the
Verilog-A source is compiled with OpenVAF and loaded as an OSDI plugin. The public source is
version 111.2.1, not 107: at TT, on-current comes out 6 to 9 % below the ASAP7 paper's tables.
"""
import os
import re
import subprocess
import threading
from pathlib import Path

from .. import config

VA_REPO = "https://github.com/dwarning/VA-Models.git"
VA_COMMIT = "bae7b09f6c423cad8564a220151d894619e30d1b"
VA_DIR = "code/bsimcmg/vacode"
CORNERS = ("TT", "FF", "SS")
# in the 107 cards, unknown to the 111 source
_DROPPED = ("version", "coremod", "capmod", "nseg", "etaqm")


def _source() -> Path:
    return Path(os.environ.get("ASRAM_BSIMCMG_VA",
                               config.BUILD / "models" / "VA-Models" / VA_DIR / "bsimcmg.va"))


def fetch() -> Path:
    """Download the pinned BSIM-CMG Verilog-A source."""
    src = _source()
    if src.exists():
        return src
    repo = config.BUILD / "models" / "VA-Models"
    repo.mkdir(parents=True, exist_ok=True)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, timeout=120)

    git("init", "-q")
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", VA_REPO, VA_COMMIT)
    git("checkout", "-q", VA_COMMIT, "--", VA_DIR)
    return src


def available() -> bool:
    return bool(_source().exists() and config.PDK.exists()
                and config.find_tool("ngspice") and config.find_tool("openvaf"))


def _partial(out: Path) -> Path:
    """Name to write `out` under before renaming it, so that simulations running at the same time never
    see half a file."""
    return out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}")


def osdi() -> Path:
    out = config.BUILD / "models" / "bsimcmg.osdi"
    if not out.exists():
        if not _source().exists():
            raise FileNotFoundError("BSIM-CMG source missing; run `asram fetch-models`")
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = _partial(out)
        subprocess.run([config.tool("openvaf"), str(_source()), "-o", str(partial)],
                       check=True, capture_output=True, timeout=300)
        partial.replace(out)
    return out


def cards(corner: str) -> Path:
    if corner not in CORNERS:
        raise ValueError(f"corner must be one of {CORNERS}")
    text = (config.PDK / "models" / "hspice" / f"7nm_{corner}.pm").read_text()
    text = re.sub(r"\.model\s+(\w+)\s+(nmos|pmos)\s+level\s*=\s*72",
                  lambda m: f".model {m[1]} bsimcmg_va type={int(m[2] == 'nmos')}", text)
    text = re.sub(rf"\b({'|'.join(_DROPPED)})\s*=\s*\S+", "", text)
    lines = [ln for ln in text.splitlines() if ln.strip(" +") and not ln.startswith("*")]
    out = config.BUILD / "models" / f"{corner}.lib"
    text = "\n".join(lines) + "\n"
    if not out.exists() or out.read_text() != text:
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = _partial(out)
        partial.write_text(text)
        partial.replace(out)
    return out
