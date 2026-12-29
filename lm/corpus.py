"""Two texts of the same size from what is already on the machine: manual pages
(English prose) and the Go standard library (code). Writes ../data/text/{man,go}.txt
"""
import glob
import hashlib
import os
import subprocess

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("../data/text", exist_ok=True)


def clean(text):
    return "".join(c for c in " ".join(text.split()) if 32 <= ord(c) < 127)


pages = [subprocess.run(f"man {p} | col -b", shell=True, capture_output=True, text=True).stdout
         for p in ("bash", "curl", "rsync", "ssh", "ssh_config", "zshall")]
man = clean(" ".join(pages))
open("../data/text/man.txt", "w").write(man)

root = subprocess.run(["go", "env", "GOROOT"], capture_output=True, text=True).stdout.strip() + "/src/"
files = [f for f in glob.glob(root + "**/*.go", recursive=True)
         if not f.endswith("_test.go") and "/testdata/" not in f and "/vendor/" not in f]
code, size = [], 0
for f in sorted(files, key=lambda f: hashlib.md5(f[len(root):].encode()).hexdigest()):  # a fixed shuffle
    text = open(f, errors="ignore").read()
    if text.startswith("// Copyright"):  # the same licence header in every file
        text = text.split("\n\n", 1)[-1]
    text = clean(text)
    code.append(text)
    size += len(text) + 1
    if size >= len(man):
        break
open("../data/text/go.txt", "w").write(" ".join(code)[:len(man)])
print("man", len(man), "characters; go", min(size, len(man)))
