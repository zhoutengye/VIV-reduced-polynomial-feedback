"""Check the Galerkin model results in a temporary directory."""
from pathlib import Path
import shutil, subprocess, sys, tempfile
root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Disable Python optimisation to run the checks.")
def run(path):
    subprocess.run([sys.executable,"-B",str(path)],check=True,cwd=path.parent)
with tempfile.TemporaryDirectory() as tmp:
    rom = Path(tmp)/"ROM"
    shutil.copytree(root,rom)
    for script in ["verify_data.py","verify_global_certificate_independent.py","verify_exponential_constants.py"]:
        run(rom/script)
print("Verified recorded comparisons and 12-term Galerkin stability identities.")
