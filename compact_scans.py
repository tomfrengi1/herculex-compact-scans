"""Serves scans published only as compact Zarr 3 (vc-delta3d) in the plain Zarr 2 layout that HerculeX reads."""

import argparse
import gzip
import http.client
import http.server
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    import vc_delta3d
except ImportError:
    sys.exit("compact-scans: install the decoder first: pip install 'vc-delta3d>=0.3.2'")

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HOST = "127.0.0.1"
PRODUCT = "ome-zarr"
COMPACT = "ome-zarr-vcd3d"
MARK = "compact-scans"
EMPTY = (1 << 64) - 1
SIDE = 128
STOPS = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)]


class Kept:
    """A bounded table of results that computes each missing entry once."""

    def __init__(self, limit):
        self.limit = limit
        self.items = OrderedDict()
        self.locks = {}
        self.lock = threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            gate = self.locks.setdefault(key, threading.Lock())
        with gate:
            with self.lock:
                if key in self.items:
                    return self.items[key]
            value = make()
            with self.lock:
                self.items[key] = value
                self.locks.pop(key, None)
                while len(self.items) > self.limit:
                    self.items.popitem(last=False)
            return value


class Link(threading.local):
    """One kept-open connection per thread, through the proxy the environment names."""

    host = None
    line = None

    def connect(self, parts):
        if self.host == parts[:2] and self.line:
            return self.line
        self.close()
        secure = parts.scheme == "https"
        kind = http.client.HTTPSConnection if secure else http.client.HTTPConnection
        proxy = urllib.request.getproxies().get(parts.scheme)
        if proxy and secure and not urllib.request.proxy_bypass(parts.hostname):
            way = urllib.parse.urlsplit(proxy)
            self.line = kind(way.hostname, way.port, timeout=60)
            self.line.set_tunnel(parts.hostname, parts.port or 443)
        else:
            self.line = kind(parts.netloc, timeout=60)
        self.host = parts[:2]
        return self.line

    def close(self):
        if self.line:
            self.line.close()
        self.line = None


LINK = Link()
FETCH = ThreadPoolExecutor(32)


def download(url, span=None, attempts=6):
    """Returns the bytes of a URL or of one byte range, or None where the bucket has no object."""
    parts = urllib.parse.urlsplit(url)
    headers = {"User-Agent": "HerculeX-compact/1"}
    if span:
        headers["Range"] = f"bytes={span}"
    for attempt in range(attempts):
        try:
            line = LINK.connect(parts)
            line.request("GET", urllib.parse.quote(parts.path), headers=headers)
            answer = line.getresponse()
            body = answer.read()
            if answer.status == 404:
                return None
            if answer.status == (206 if span else 200):
                return body
            problem = f"HTTP {answer.status}"
            if answer.status < 500 and answer.status != 429:
                break
        except (OSError, http.client.HTTPException) as e:
            LINK.close()
            problem = e
        if attempt:
            time.sleep(min(20, 2**attempt))
    raise OSError(f"cannot read {url}: {problem}")


class Level:
    """One resolution level of a compact scan, read as plain 128-voxel chunks."""

    def __init__(self, url):
        self.url = url
        meta = json.loads(download(f"{url}/zarr.json") or b"null")
        if not meta:
            raise FileNotFoundError(url)
        codec = meta["codecs"][0]
        inner = codec.get("configuration", {})
        chain = [c["name"] for c in inner.get("codecs", [])]
        if (
            meta["data_type"] != "uint8"
            or len(meta["codecs"]) != 1
            or codec["name"] != "sharding_indexed"
            or chain != ["bytes", "vc-delta3d"]
            or [c["name"] for c in inner["index_codecs"]] != ["bytes", "crc32c"]
            or inner.get("index_location", "end") != "end"
            or meta["chunk_key_encoding"]["name"] != "default"
        ):
            raise ValueError(f"{url} is not a compact uint8 scan")
        self.shape = meta["shape"]
        self.shard = meta["chunk_grid"]["configuration"]["chunk_shape"]
        self.leaf = inner["chunk_shape"]
        self.fill = int(meta["fill_value"] or 0)
        self.separator = meta["chunk_key_encoding"].get("configuration", {}).get("separator", "/")
        if any(SIDE % n for n in self.leaf) or any(a % b for a, b in zip(self.shard, self.leaf, strict=True)):
            raise ValueError(f"{url} has chunks that do not divide {SIDE}")
        self.per_shard = [a // b for a, b in zip(self.shard, self.leaf, strict=True)]
        self.indexes = Kept(256)

    def plain_metadata(self):
        return {
            "zarr_format": 2,
            "shape": self.shape,
            "chunks": [SIDE] * 3,
            "dtype": "|u1",
            "compressor": None,
            "filters": None,
            "fill_value": self.fill,
            "order": "C",
            "dimension_separator": "/",
        }

    def index(self, key):
        nz, ny, nx = self.per_shard
        size = nz * ny * nx * 16

        def read():
            url = f"{self.url}/c/{self.separator.join(map(str, key))}"
            body = FETCH.submit(download, url, f"-{size + 4}").result()
            if body is None:
                return None
            if len(body) != size + 4:
                raise OSError(f"{url} has a short index")
            return url, body

        return self.indexes.get(key, read)

    def stored(self, key):
        """Groups the compact chunks inside one plain chunk by their shard, as offset, length and place."""
        shards = {}
        counts = [SIDE // n for n in self.leaf]
        for z in range(counts[0]):
            for y in range(counts[1]):
                for x in range(counts[2]):
                    leaf = [k * c + i for k, c, i in zip(key, counts, (z, y, x), strict=True)]
                    found = self.index(tuple(i // n for i, n in zip(leaf, self.per_shard, strict=True)))
                    if found is None:
                        continue
                    a, b, c = (i % n for i, n in zip(leaf, self.per_shard, strict=True))
                    at = ((a * self.per_shard[1] + b) * self.per_shard[2] + c) * 16
                    offset, length = struct.unpack_from("<QQ", found[1], at)
                    if offset != EMPTY:
                        shards.setdefault(found[0], []).append((offset, length, (z, y, x)))
        return shards

    def chunk(self, key):
        """Returns one plain chunk, or None when the scan stores nothing there."""
        shards = self.stored(key)
        if not shards:
            return None
        runs = []
        for url, parts in shards.items():
            for part in sorted(parts):
                if runs and runs[-1][0] == url and runs[-1][2] == part[0]:
                    runs[-1][2] += part[1]
                    runs[-1][3].append(part)
                else:
                    runs.append([url, part[0], part[0] + part[1], [part]])
        bodies = [FETCH.submit(download, url, f"{first}-{last - 1}") for url, first, last, _ in runs]
        out = np.full((SIDE,) * 3, self.fill, np.uint8)
        for (url, first, last, members), body in zip(runs, bodies, strict=True):
            data = body.result()
            if data is None or len(data) != last - first:
                raise OSError(f"{url} changed while it was read")
            for offset, length, place in members:
                packed = data[offset - first : offset - first + length]
                voxels = np.frombuffer(vc_delta3d.decompress(packed, math.prod(self.leaf)), np.uint8)
                cut = tuple(slice(p * n, (p + 1) * n) for p, n in zip(place, self.leaf, strict=True))
                out[cut] = voxels.reshape(self.leaf)
        return out.tobytes()


class Scans:
    """The compact scans on offer by the path under which HerculeX asks for them."""

    def __init__(self, urls):
        self.urls = urls
        self.levels = Kept(64)
        self.chunks = Kept(48)

    def read(self, path):
        for name, url in self.urls.items():
            if path.startswith(name + "/"):
                break
        else:
            return None
        rest = path[len(name) + 1 :]
        if rest == ".zgroup":
            return b'{"zarr_format": 2}'
        if rest == ".zattrs":
            group = json.loads(download(f"{url}/zarr.json"))
            sets = group["attributes"]["ome"]["multiscales"][0]["datasets"]
            axes = [{"name": a, "type": "space"} for a in "zyx"]
            data = []
            for d in sets:
                step = {"type": "scale", "scale": [float(2 ** int(d["path"]))] * 3}
                data.append({"path": d["path"], "coordinateTransformations": [step]})
            return json.dumps({"multiscales": [{"version": "0.4", "axes": axes, "datasets": data}]}).encode()
        match = re.fullmatch(r"(\d+)/(?:(\.zarray)|(\d+)/(\d+)/(\d+))", rest)
        if not match:
            return None
        try:
            level = self.levels.get((url, match[1]), lambda: Level(f"{url}/{match[1]}"))
        except FileNotFoundError:
            return None
        if match[2]:
            return json.dumps(level.plain_metadata()).encode()
        key = tuple(int(match[i]) for i in (3, 4, 5))
        if any(k * SIDE >= n for k, n in zip(key, level.shape, strict=True)):
            return None
        return self.chunks.get((level.url, key), lambda: level.chunk(key))


class Handler(http.server.BaseHTTPRequestHandler):
    """Answers GET and HEAD, whole or by byte range, as the bucket does for plain scans."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def answer(self, status, body=b"", headers=()):
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        try:
            body = self.server.scans.read(self.path.split("?")[0].strip("/"))
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            print(f"compact-scans: {self.path}: {e}", file=sys.stderr, flush=True)
            self.answer(502)
            return
        if body is None:
            self.answer(404)
            return
        span = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if not span:
            self.answer(200, body, [("Accept-Ranges", "bytes")])
            return
        first, last = int(span[1]), min(int(span[2] or len(body) - 1), len(body) - 1)
        if first > last:
            self.answer(416, headers=[("Content-Range", f"bytes */{len(body)}")])
            return
        self.answer(206, body[first : last + 1], [("Content-Range", f"bytes {first}-{last}/{len(body)}")])

    do_HEAD = do_GET

    def log_message(self, *_):
        pass


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def compact_only(catalog):
    """Yields the sample, scan, volume and compact path of every scan without a plain product."""
    for sample, entry in catalog["samples"].items():
        for scan, volume in (entry.get("volumes") or {}).items():
            products = {p["type"]: p for p in volume.get("data", []) if not p.get(MARK)}
            if PRODUCT not in products and COMPACT in products:
                yield sample, scan, volume, products[COMPACT]["origins"][0]["path"].strip("/")


def local_products(catalog):
    """Yields each volume that carries a local product, with the port it points to."""
    for entry in catalog["samples"].values():
        for volume in (entry.get("volumes") or {}).values():
            for product in volume.get("data", []):
                if product.get(MARK):
                    yield volume, product["origins"][0]["access_roots"][0]["port"]


def withdraw(catalog, port=None):
    """Takes out the local products of one port, or of every port."""
    for volume, held in list(local_products(catalog)):
        if port in (None, held):
            volume["data"] = [p for p in volume["data"] if not p.get(MARK)]


def offer(catalog, port, standing):
    """Adds a plain product on this machine for each scan that has only a compact one."""
    withdraw(catalog)
    found = list(compact_only(catalog))
    for sample, _, volume, _ in found:
        root = {"type": "http", "url": f"http://{HOST}:{port}", "port": port, "standing": standing}
        origin = {"path": f"{sample}/volumes/{volume['long_id']}/", "access_roots": [root]}
        volume["data"].append({"type": PRODUCT, MARK: True, "origins": [origin]})
    return len(found)


def answering(catalog):
    """Returns the port of the server that offers scans in this catalog and whether it stands alone, or None."""
    for volume, port in local_products(catalog):
        origin = next(p for p in volume["data"] if p.get(MARK))["origins"][0]
        line = http.client.HTTPConnection(HOST, port, timeout=5)
        try:
            line.request("GET", f"/{origin['path']}.zgroup")
            if line.getresponse().status == 200:
                return port, origin["access_roots"][0]["standing"]
        except (OSError, http.client.HTTPException):
            pass
        finally:
            line.close()
        break
    return None


def save(path, catalog):
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(catalog))
    part.replace(path)


def run_script():
    return Path(__file__).resolve().parents[2] / "run.sh"


def catalog_path():
    library = os.environ.get("HERCULEX_LIBRARY")
    if not library:
        run = subprocess.run([run_script(), "paths", "library"], check=False, stdout=subprocess.PIPE, text=True)
        library = run.stdout.strip()
        if run.returncode or not library:
            sys.exit("compact-scans: cannot find the library; run ./run.sh setup, or pass --catalog FILE")
    return Path(library) / "catalog" / "metadata.json"


def run_command(command):
    """Runs one HerculeX command and returns its exit code, also when it is interrupted."""
    child = subprocess.Popen([run_script(), *command])
    try:
        return child.wait()
    except KeyboardInterrupt:
        for stop in (None, child.terminate, child.kill):
            if stop:
                stop()
            try:
                child.wait(5)
                break
            except subprocess.TimeoutExpired:
                continue
        return 130


def serve(path, catalog, urls, port, command):
    """Offers the scans while the command runs, or until it is interrupted."""
    try:
        server = Server((HOST, port), Handler)
    except OSError as e:
        sys.exit(f"compact-scans: cannot use port {port}: {e.strerror}; choose another with --port")
    with server:
        port = server.server_port
        server.scans = Scans(urls)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for name in STOPS:
            if signal.getsignal(name) != signal.SIG_IGN:
                signal.signal(name, signal.default_int_handler)
        try:
            count = offer(catalog, port, not command)
            save(path, catalog)
            catalog.clear()
            print(f"{count} compact scans on http://{HOST}:{port}", flush=True)
            if command:
                return run_command(command)
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 130 if command else 0
        finally:
            for name in STOPS:
                signal.signal(name, signal.SIG_IGN)
            catalog = json.loads(path.read_text())
            withdraw(catalog, port)
            save(path, catalog)
            FETCH.shutdown(wait=False, cancel_futures=True)


def main():
    ap = argparse.ArgumentParser(prog="./run.sh compact-scans", description=__doc__)
    ap.add_argument("--list", action="store_true", help="name the scans this makes readable and stop")
    ap.add_argument("--refresh", action="store_true", help="download the scan catalog again first")
    ap.add_argument("--remove", action="store_true", help="take local entries out of the catalog after a crash")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--root", default=BUCKET, help="where the compact scans are published")
    ap.add_argument("--catalog", type=Path, help="scan catalog to extend, instead of the library's")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="run.sh command to run with these scans, such as unwrap")
    args = ap.parse_args()
    path, root = args.catalog or catalog_path(), args.root.rstrip("/")
    running = answering(json.loads(path.read_text())) if path.is_file() else None
    if args.refresh:
        body = download(f"{root}/metadata.json")
        if body is None:
            sys.exit(f"compact-scans: no scan catalog at {root}")
        path.parent.mkdir(parents=True, exist_ok=True)
        catalog = json.loads(gzip.decompress(body) if body.startswith(b"\x1f\x8b") else body)
        if running:
            offer(catalog, *running)
        save(path, catalog)
    if not path.is_file():
        sys.exit(f"compact-scans: no scan catalog at {path}; add --refresh to download it")
    catalog = json.loads(path.read_text())
    if args.remove:
        withdraw(catalog)
        save(path, catalog)
        return 0
    found = list(compact_only(catalog))
    if args.list:
        for sample, scan, volume, _ in found:
            print(f"{sample}:{scan}  {volume['long_id']}")
        return 0
    if not found:
        sys.exit(f"compact-scans: {path} names no such scan; add --refresh if it is old")
    if running:
        port, standing = running
        if args.command and not standing:
            sys.exit("compact-scans: another command has the scans; for two at once start ./run.sh compact-scans alone")
        print(f"compact scans are already on http://{HOST}:{port}", flush=True)
        return run_command(args.command) if args.command else 0
    urls = {f"{sample}/volumes/{volume['long_id']}": f"{root}/{place}" for sample, _, volume, place in found}
    return serve(path, catalog, urls, args.port, args.command)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
