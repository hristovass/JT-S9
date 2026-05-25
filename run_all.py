import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
scripts = [
    BASE / "src" / "01_generate_dataset.py",
    BASE / "src" / "02_run_models.py",
    BASE / "src" / "03_analyze_results.py",
]
for script in scripts:
    print("\n===", script.name, "===")
    subprocess.check_call([sys.executable, str(script)], cwd=BASE)
