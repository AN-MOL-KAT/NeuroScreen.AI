"""
========================================================================================
Launcher for NeuroScreen AI Dashboard
========================================================================================
Usage:
  python run_dashboard.py          (Launches the modern web dashboard)
  python run_dashboard.py --stream (Launches the Streamlit dashboard)
========================================================================================
"""

import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.resolve()

if "--stream" in sys.argv or "--streamlit" in sys.argv:
    print("🚀 Launching Streamlit Dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_app.py")])
else:
    print("🚀 Launching NeuroScreen AI Web Dashboard...")
    subprocess.run([sys.executable, str(ROOT / "web_app.py")])
