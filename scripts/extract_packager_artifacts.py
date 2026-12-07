"""Pull the app.json, pkg.json, requirements and Dockerfile that `monai-deploy package -l DEBUG` prints into
its log, and write them as files. Usage: extract_packager_artifacts.py <package.log> <out_dir>"""
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(errors="replace")
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
blocks = {
    "app.json": r"=+ Begin app\.json =+\n(.*?)\n=+ End app\.json =+",
    "pkg.json": r"=+ Begin pkg\.json =+\n(.*?)\n=+ End pkg\.json =+",
    "Dockerfile": r"=+ Begin Dockerfile =+\n(.*?)\n=+ End Dockerfile =+",
}
for name, pat in blocks.items():
    m = re.search(pat, log, re.S)
    if m:
        text = re.sub(r"\n{3,}", "\n\n", m.group(1).strip()) + "\n"
        (out / name).write_text(text)
        print("wrote", out / name)
req = re.findall(r"\(packager\.builder\) -   (.*)", log)
if req:
    (out / "requirements.txt").write_text("\n".join(r for r in req if r.strip()) + "\n")
    print("wrote", out / "requirements.txt")
