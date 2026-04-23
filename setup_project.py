"""
Makefile-style helper script.
Run `python setup_project.py` to bootstrap the project from scratch.
"""

import subprocess
import sys
from pathlib import Path


def run(cmd, check=True):
    print(f"\n$ {cmd}")
    result = subprocess.run(cmd, shell=True, check=check)
    return result.returncode


def main():
    print("=" * 60)
    print("  🔐 FRAUD DETECTION SYSTEM — PROJECT SETUP")
    print("=" * 60)

    # 1. Create output directories (not tracked by git)
    for d in ["results/plots", "models/saved", "results"]:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created {d}/")

    # 2. Install dependencies
    print("\n📦 Installing dependencies...")
    run(f"{sys.executable} -m pip install -r requirements.txt")

    # 3. Generate dataset
    print("\n📊 Generating synthetic dataset...")
    run(f"{sys.executable} data/generate_dataset.py")

    # 4. Run tests
    print("\n🧪 Running tests...")
    rc = run(f"{sys.executable} -m pytest tests/ -v --tb=short", check=False)
    if rc != 0:
        print("⚠️  Some tests failed. Check output above.")
    else:
        print("✅ All tests passed!")

    print("\n" + "=" * 60)
    print("  🚀 READY! Next steps:")
    print("=" * 60)
    print("  Train models:      python train.py")
    print("  Train (no AE):     python train.py --skip-ae")
    print("  Run inference:     python predict.py --input data/transactions.csv")
    print("  Launch dashboard:  python dashboard/app.py")
    print("  Open notebook:     jupyter notebook notebooks/fraud_detection_eda.ipynb")
    print("=" * 60)


if __name__ == "__main__":
    main()
