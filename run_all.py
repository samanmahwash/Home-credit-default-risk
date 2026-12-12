"""exectues the notebooks in order"""
import subprocess, sys
from pathlib import Path
for nb in sorted(Path("notebooks").glob("*.ipynb")):
    print("running", nb.name, flush=True)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=7200", str(nb)], check=True)

