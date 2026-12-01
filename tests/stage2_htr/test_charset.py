import csv
import json
from pathlib import Path
import subprocess
import sys


def test_charset_publishes_only_after_passing_qa(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    manifest = tmp_path / "htr_all.csv"
    output = tmp_path / "vocab"
    reports = tmp_path / "reports"
    output.mkdir()
    vocabulary_txt = output / "charset_synth100k.txt"
    vocabulary_json = output / "charset_synth100k.json"
    vocabulary_txt.write_bytes(b"previous text vocabulary")
    vocabulary_json.write_bytes(b'{"previous": true}')

    def build(text):
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows([["text"], [text]])
        return subprocess.run(
            [sys.executable, str(project_root / "src/stage2_htr/build_charset.py"),
             "--manifest", str(manifest), "--output-dir", str(output), "--report-dir", str(reports)],
            cwd=project_root, capture_output=True, text=True, encoding="utf-8",
        )

    report = reports / "charset_synth100k_report.json"
    assert build("क").returncode == 1
    assert vocabulary_txt.read_bytes() == b"previous text vocabulary"
    assert vocabulary_json.read_bytes() == b'{"previous": true}'
    assert json.loads(report.read_text(encoding="utf-8"))["qa_status"] == "FAIL"
    assert (reports / "charset_synth100k_report.md").is_file()

    text = "क्क।॥०१२३४५६७८९"
    result = build(text)
    assert result.returncode == 0, result.stderr
    charset = json.loads(vocabulary_json.read_text(encoding="utf-8"))
    assert charset["blank_id"] == 0
    assert set(charset["characters"]) == set(text)
    assert vocabulary_txt.read_text(encoding="utf-8").splitlines() == charset["characters"]
    assert json.loads(report.read_text(encoding="utf-8"))["qa_status"] == "PASS"
