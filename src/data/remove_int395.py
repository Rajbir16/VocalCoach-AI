"""
Remove all occurrences of 'INT 395' / 'INT395' in app/
"""

from pathlib import Path
import re

app_dir = Path(__file__).resolve().parent.parent.parent / "app"

for py_file in app_dir.rglob("*.py"):
    text = py_file.read_text(encoding="utf-8")
    
    # Replacements
    modified = text
    modified = re.sub(r"\(INT395\)", "", modified)
    modified = re.sub(r"INT395 Capstone Project", "AI Capstone Project", modified)
    modified = re.sub(r"INT395 University Capstone Project", "VocalCoach AI Capstone Project", modified)
    modified = re.sub(r"INT395 University Project", "Communication & Interview Coach", modified)
    modified = re.sub(r"INT 395 University Project", "Communication & Interview Coach", modified)
    modified = re.sub(r"INT395", "", modified)
    modified = re.sub(r"INT 395", "", modified)
    
    # Clean up double spaces or awkward phrasing
    modified = re.sub(r"Developed for \*\*\*\*\.", "Developed for professional and academic placement readiness.", modified)
    modified = re.sub(r"Developed for \*\* \*\*\.", "Developed for professional and academic placement readiness.", modified)
    modified = re.sub(r"\s+\)", ")", modified)
    modified = re.sub(r"\(\s+", "(", modified)
    
    if modified != text:
        py_file.write_text(modified, encoding="utf-8")
        print(f"Updated: {py_file.relative_to(app_dir.parent)}")
    else:
        print(f"No changes needed: {py_file.name}")
