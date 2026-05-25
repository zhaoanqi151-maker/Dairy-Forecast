import sys
import os
from pathlib import Path

# 确保在项目根目录
project_root = Path(__file__).parent
os.chdir(project_root)

# 运行 streamlit
import streamlit.web.cli as stcli

sys.argv = [
    "streamlit",
    "run",
    "src/app.py",
    "--server.headless=true",
    "--server.port=8501",
    "--browser.gatherUsageStats=false"
]

if __name__ == "__main__":
    sys.exit(stcli.main())
