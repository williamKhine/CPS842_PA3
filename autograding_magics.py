from IPython.core.magic import Magics, cell_magic, magics_class
from pathlib import Path
import shlex

@magics_class
class AutogradingMagics(Magics):
    @cell_magic
    def tee(self, line, cell):
        paths = shlex.split(line)
        if len(paths) != 1:
            raise ValueError("Usage: %%tee submission/filename.py")
        result = self.shell.run_cell(cell)
        result.raise_error()
        path = Path(paths[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(cell, encoding="utf-8")

def load_ipython_extension(ipython):
    ipython.register_magics(AutogradingMagics)
