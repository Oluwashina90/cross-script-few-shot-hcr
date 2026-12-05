from pathlib import Path
import hashlib, json, ast
root=Path(__file__).resolve().parent
for name, expected in json.loads((root/'SHA256SUMS.json').read_text()).items():
    p=root/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name
    if name.startswith('historical/') and p.suffix=='.py': ast.parse(p.read_bytes())
print('PASS: package hashes and historical Python syntax')
