"""fpjump: single-operator dual force-plate analysis for CMJ, drop jump and IMTP."""
from .cmj import analyse_cmj
from .dropjump import analyse_dropjump
from .imtp import analyse_imtp
from .io import Trial, load_capstone

__all__ = ["Trial", "load_capstone", "analyse_cmj", "analyse_dropjump", "analyse_imtp"]
__version__ = "0.1.0"
