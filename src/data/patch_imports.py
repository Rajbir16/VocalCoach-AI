"""
Patch import headers in app/pages/ for foolproof Streamlit execution
"""

import re
from pathlib import Path

pages_dir = Path(__file__).resolve().parent.parent.parent / "app" / "pages"

for py_file in pages_dir.glob("*.py"):
    content = py_file.read_text(encoding="utf-8")
    
    # Replace the sys.path insertion and import
    old_pattern = r'PROJECT_ROOT = Path\(__file__\)\.resolve\(\)\.parent\.parent\.parent\s*if str\(PROJECT_ROOT\) not in sys\.path:\s*sys\.path\.insert\(0, str\(PROJECT_ROOT\)\)\s*from app\.components\.ui_utils import (.*?)\n'
    
    match = re.search(old_pattern, content)
    if match:
        imported_names = match.group(1).strip()
        replacement = (
            'PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent\n'
            'APP_DIR = PROJECT_ROOT / "app"\n'
            'for p in [str(PROJECT_ROOT), str(APP_DIR)]:\n'
            '    if p not in sys.path:\n'
            '        sys.path.insert(0, p)\n'
            '\n'
            'try:\n'
            f'    from app.components.ui_utils import {imported_names}\n'
            'except ModuleNotFoundError:\n'
            f'    from components.ui_utils import {imported_names}\n'
        )
        new_content = re.sub(old_pattern, replacement, content)
        py_file.write_text(new_content, encoding="utf-8")
        print(f"Patched: {py_file.name}")
    else:
        print(f"Pattern not found in: {py_file.name}")
