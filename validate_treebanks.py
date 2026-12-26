import subprocess
import sys
from pathlib import Path

SAMPLES_DIR = Path("ud-treebanks-v2.18-samples-romanized-clean")
VALIDATE_SCRIPT = Path("tools/validate.py")
LOG_PATH = Path("validation_report.txt")

failed = []
total = 0

with LOG_PATH.open("w", encoding="utf-8") as log:
    for conllu_path in sorted(SAMPLES_DIR.glob("*/*.conllu")):
        total += 1
        lang = conllu_path.name.split("_", 1)[0]
        with conllu_path.open("r", encoding="utf-8") as infile:
            result = subprocess.run(
                [
                    sys.executable,
                    str(VALIDATE_SCRIPT),
                    "--lang",
                    lang,
                    "--max-err=0",
                ],
                stdin=infile,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        if result.returncode != 0:
            output = (result.stdout + result.stderr).strip()
            failed.append(conllu_path)
            log.write(
                f"=== FAIL ({result.returncode}): {conllu_path} (lang={lang}) ===\n"
            )
            log.write(output + "\n\n")

print(f"Checked {total} files: {total - len(failed)} passed, {len(failed)} failed.")
print(f"Details written to {LOG_PATH}")
