from pathlib import Path
from path_access import vulnerable_read_log_file, hardened_read_log_file

MODULE_DIR = Path(__file__).resolve().parent
SAFE_DIR = MODULE_DIR / "sample_logs"
OUTSIDE_DIR = MODULE_DIR / "lab_private"

def setup_files():
    SAFE_DIR.mkdir(exist_ok=True)
    OUTSIDE_DIR.mkdir(exist_ok=True)
    (SAFE_DIR / "normal.log").write_text("normal lab log", encoding="utf-8")
    (OUTSIDE_DIR / "marker.txt").write_text("LAB-ONLY-OUTSIDE-MARKER", encoding="utf-8")

def test_vulnerable_reads_normal_file():
    setup_files()
    assert vulnerable_read_log_file("normal.log") == "normal lab log"

def test_vulnerable_crosses_boundary_in_lab():
    setup_files()
    assert vulnerable_read_log_file("../lab_private/marker.txt") == "LAB-ONLY-OUTSIDE-MARKER"

def test_hardened_reads_normal_file():
    setup_files()
    assert hardened_read_log_file("normal.log") == "normal lab log"

def test_hardened_rejects_outside_marker():
    setup_files()
    assert hardened_read_log_file("../lab_private/marker.txt").startswith("Access denied")

def test_hardened_rejects_missing_file():
    setup_files()
    assert hardened_read_log_file("not-present.log").startswith("Access denied")
