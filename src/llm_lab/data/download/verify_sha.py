import hashlib
import sys

h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(16 << 20), b""):
        h.update(chunk)
print(h.hexdigest())
