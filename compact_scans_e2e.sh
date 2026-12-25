#!/bin/sh
set -eu
python3 -c 'import vc_delta3d' 2>/dev/null || {
    echo "skipped: vc-delta3d is not installed"
    exit 0
}
python3 -I - <<'PY'
import functools
import gzip
import http.server
import json
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import vc_delta3d

for name in (signal.SIGINT, signal.SIGHUP):
    signal.signal(name, signal.default_int_handler)
LEAF, SHARD, SHAPE = 64, (192, 256, 256), (300, 260, 200)
rng = np.random.default_rng(0)
values = np.add.outer(np.add.outer(np.arange(SHAPE[0]), np.arange(SHAPE[1])), np.arange(SHAPE[2]))
values = ((values + rng.integers(0, 9, SHAPE)) % 251 + 1).astype(np.uint8)
values[128:256, :128, :128] = 0
padded = np.zeros([(n + 127) // 128 * 128 for n in SHAPE], np.uint8)
padded[tuple(slice(n) for n in SHAPE)] = values


class Upstream(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if "stuck" in self.path:
            time.sleep(60)
        if not path.is_file():
            self.send_error(404)
            return
        body, status, span = path.read_bytes(), 200, self.headers.get("Range")
        if span:
            first, last = span.removeprefix("bytes=").split("-")
            body = body[-int(last) :] if not first else body[int(first) : int(last) + 1]
            status = 206
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def publish(folder):
    codecs = [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "vc-delta3d", "configuration": {}}]
    index = [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}]
    inner = {"chunk_shape": [LEAF] * 3, "codecs": codecs, "index_codecs": index, "index_location": "end"}
    array = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": SHAPE,
        "data_type": "uint8",
        "fill_value": 0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": SHARD}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "sharding_indexed", "configuration": inner}],
    }
    (folder / "0").mkdir(parents=True)
    (folder / "0" / "zarr.json").write_text(json.dumps(array))
    group = {"attributes": {"ome": {"multiscales": [{"datasets": [{"path": "0"}]}]}}}
    (folder / "zarr.json").write_text(json.dumps(group))
    for key in np.ndindex(*((n + s - 1) // s for n, s in zip(SHAPE, SHARD, strict=True))):
        body, table = b"", b""
        for part in np.ndindex(*(s // LEAF for s in SHARD)):
            at = [k * s + p * LEAF for k, s, p in zip(key, SHARD, part, strict=True)]
            leaf = np.zeros([LEAF] * 3, np.uint8)
            seen = values[tuple(slice(a, a + LEAF) for a in at)]
            leaf[tuple(slice(n) for n in seen.shape)] = seen
            if not leaf.any():
                table += struct.pack("<QQ", 2**64 - 1, 2**64 - 1)
                continue
            packed = vc_delta3d.compress(leaf.tobytes(), *leaf.shape, 1)
            table += struct.pack("<QQ", len(body), len(packed))
            body += packed
        path = folder / "0" / "c" / "/".join(map(str, key))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body + table + bytes(4))


def status(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError:
        return None


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    publish(root / "S" / "volumes" / "1.vcd3d.zarr")
    compact = {"type": "ome-zarr-vcd3d", "origins": [{"path": "S/volumes/1.vcd3d.zarr/"}]}
    stuck = {"type": "ome-zarr-vcd3d", "origins": [{"path": "S/volumes/stuck.vcd3d.zarr/"}]}
    plain = {"type": "ome-zarr", "origins": [{"path": "S/volumes/2.zarr/"}]}
    volumes = {"1": {"long_id": "1.zarr", "data": [compact]}, "2": {"long_id": "2.zarr", "data": [plain, compact]}}
    volumes["3"] = {"long_id": "3.zarr", "data": [stuck]}
    catalog = root / "library" / "catalog" / "metadata.json"
    before = {"samples": {"S": {"volumes": volumes}}}
    (root / "metadata.json").write_bytes(gzip.compress(json.dumps(before).encode()))
    handler = functools.partial(Upstream, directory=tmp)
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    program = root / "scans" / "transfer" / "compact_scans.py"
    program.parent.mkdir(parents=True)
    shutil.copy("scans/transfer/compact_scans.py", program)
    (root / "run.sh").write_text('#!/bin/sh\n[ "$1" != wait ] || exec sleep 60\ncp "$1" "$1.seen"\nexit 7\n')
    (root / "run.sh").chmod(0o755)
    command = [sys.executable, str(program), "--catalog", str(catalog), "--port", "0"]
    command += ["--root", f"http://127.0.0.1:{upstream.server_port}"]
    listed = subprocess.run([*command, "--refresh", "--list"], stdout=subprocess.PIPE, text=True, check=True).stdout
    assert listed == "S:1  1.zarr\nS:3  3.zarr\n", listed
    assert json.loads(catalog.read_text()) == before
    server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        assert server.stdout.readline().startswith("2 compact scans on ")
        products = json.loads(catalog.read_text())["samples"]["S"]["volumes"]
        assert products["2"] == volumes["2"], "a scan with a plain product was changed"
        origin = products["1"]["data"][-1]["origins"][0]
        url = f"{origin['access_roots'][0]['url']}/{origin['path']}0"
        with urllib.request.urlopen(url + "/.zarray") as r:
            meta = json.load(r)
        assert (meta["shape"], meta["chunks"], meta["compressor"]) == (list(SHAPE), [128] * 3, None), meta
        empty = 0
        for key in np.ndindex(*(n // 128 for n in padded.shape)):
            want = padded[tuple(slice(k * 128, k * 128 + 128) for k in key)]
            chunk = f"{url}/{'/'.join(map(str, key))}"
            if not want.any():
                assert status(chunk) == 404, f"empty chunk {key} is served"
                empty += 1
                continue
            with urllib.request.urlopen(chunk) as r:
                assert r.read() == want.tobytes(), f"chunk {key} differs"
            span = urllib.request.Request(chunk, headers={"Range": f"bytes={5 * 128 * 128}-{9 * 128 * 128 - 1}"})
            with urllib.request.urlopen(span) as r:
                assert r.status == 206 and r.read() == want[5:9].tobytes(), f"range of chunk {key} differs"
        assert empty == 1 and status(f"{url}/9/0/0") == 404
        again = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True, timeout=20).stdout
        assert again.startswith("compact scans are already on "), again
        subprocess.run([*command, "--refresh", "--list"], stdout=subprocess.PIPE, check=True)
        assert json.loads(catalog.read_text())["samples"]["S"]["volumes"] == products, "--refresh cut off the server"
        waiting = threading.Thread(target=status, args=(url.replace("/1.zarr/", "/3.zarr/") + "/.zarray",), daemon=True)
        waiting.start()
        time.sleep(0.5)
    finally:
        server.send_signal(signal.SIGHUP)
        server.wait(10)
    assert json.loads(catalog.read_text()) == before, "the catalog kept local entries"
    server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    server.stdout.readline()
    server.kill()
    server.wait(20)
    assert json.loads(catalog.read_text()) != before
    subprocess.run([*command, "--remove"], check=True)
    assert json.loads(catalog.read_text()) == before, "local entries survived --remove"
    done = subprocess.run([*command, str(catalog)], stdout=subprocess.PIPE, text=True, check=False)
    seen = json.loads(Path(f"{catalog}.seen").read_text())
    assert done.returncode == 7 and seen != before, "the command did not run beside the server"
    assert json.loads(catalog.read_text()) == before, "the catalog kept local entries after a command"
    first = subprocess.Popen(["nohup", *command, "wait"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    first.stdout.readline()
    second = subprocess.run([*command, str(catalog)], stderr=subprocess.PIPE, text=True, check=False)
    assert second.returncode == 1 and "another command has the scans" in second.stderr, second.stderr
    first.send_signal(signal.SIGHUP)
    time.sleep(0.5)
    assert first.poll() is None, "a hang-up ended a command under nohup"
    first.send_signal(signal.SIGINT)
    assert first.wait(20) == 130
    assert json.loads(catalog.read_text()) == before, "the catalog kept local entries after an interrupt"
    upstream.shutdown()
print("compact scans are served as plain chunks, whole and by range, and the catalog is restored")
PY
