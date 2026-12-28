#!/usr/bin/env python3
"""Validate a Colab cache-reexport manifest file structurally (s557).

Dry and read-only by construction: no network/subprocess imports,
no write mode, URL-shaped arguments rejected (CLAUDE.md rule 9).
Checks schema-1 shape (s98 format, constants restated on purpose),
Colab provenance presence, path safety, and recomputes file_count,
total_bytes and the greedy parts[] plan from files[]. Does not
prove the cache exists/green (s177) or matches a tree (s98
--verify). Stdlib only.

Usage: validate_manifest.py MANIFEST.json | --self-test
"""
import argparse
import copy
import fnmatch
import hashlib
import json
import pathlib
import re
import sys
import tempfile

SECRET_PATTERNS = (".env*", "*token*", "*secret*", "*credential*",
                   "*.pem", "*.key", "id_rsa*", "id_ed25519*",
                   ".netrc", "*cookies*", "*.p12", "*.pfx")
SECRET_KEY = ("*token*", "*secret*", "*credential*", "*password*")
TOP_KEYS = {"schema", "kind", "dry_run", "label", "source_label",
            "build_ref", "compiler_commit", "green_evidence", "roots",
            "file_count", "total_bytes", "excluded_counts",
            "max_part_bytes", "parts", "files"}
COUNT_KEYS = {"secret_excluded", "symlink_skipped", "dir_skipped",
              "other_skipped"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Bad(Exception):
    pass


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def secret_name(name):
    low = name.lower()
    return any(fnmatch.fnmatch(low, p) for p in SECRET_PATTERNS)


def walk(obj, path="$"):
    """Reject secret-shaped keys / URL strings anywhere (H4)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            # schema keys are exempt: secret_excluded is a count, not a secret
            if k not in TOP_KEYS | COUNT_KEYS | {"root", "path", "size",
                    "sha256", "files", "bytes", "oversize_single"} and \
                    any(fnmatch.fnmatch(k.lower(), p) for p in SECRET_KEY):
                raise Bad(f"secret-shaped key at {path} (name withheld)")
            walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        low = obj.lower()
        if "://" in low or ".google.com" in low or \
                low.startswith(("google.com", "www.google.com")):
            raise Bad(f"URL-shaped string at {path}")


def part_plan(files, cap):
    parts, cur, cur_bytes = [], 0, 0
    for f in files:
        if cur and cur_bytes + f["size"] > cap:
            parts.append({"files": cur, "bytes": cur_bytes,
                          "oversize_single": False})
            cur, cur_bytes = 0, 0
        cur += 1
        cur_bytes += f["size"]
        if f["size"] > cap:
            parts.append({"files": cur, "bytes": cur_bytes,
                          "oversize_single": True})
            cur, cur_bytes = 0, 0
    if cur:
        parts.append({"files": cur, "bytes": cur_bytes,
                      "oversize_single": False})
    return parts


def validate(m):
    if not isinstance(m, dict):
        raise Bad("top level is not an object")
    if set(m) != TOP_KEYS:
        raise Bad(f"top-level keys {sorted(set(m) ^ TOP_KEYS)} != schema-1 set")
    walk(m)
    if m["schema"] != 1 or not is_int(m["schema"]):
        raise Bad("schema != 1")
    if m["kind"] != "cache-reexport-manifest":
        raise Bad("kind != cache-reexport-manifest")
    if m["dry_run"] is not True:
        raise Bad("dry_run is not true")
    for k in ("label", "build_ref", "compiler_commit", "green_evidence"):
        if not isinstance(m[k], str) or not m[k].strip():
            raise Bad(f"missing Colab provenance: {k}")
    if not isinstance(m["source_label"], str) or \
            not m["source_label"].startswith("[Colab"):
        raise Bad("source_label is not a [Colab ...] label")
    roots = m["roots"]
    if not isinstance(roots, list) or not roots or \
            any(not isinstance(r, str) or not r or "/" in r
                or secret_name(r) for r in roots):
        raise Bad("roots must be non-empty bare names")
    counts = m["excluded_counts"]
    if not isinstance(counts, dict) or set(counts) != COUNT_KEYS or \
            any(not is_int(v) or v < 0 for v in counts.values()):
        raise Bad("excluded_counts keys/values invalid")
    cap = m["max_part_bytes"]
    if not is_int(cap) or cap <= 0:
        raise Bad("max_part_bytes must be a positive int")
    files = m["files"]
    if not isinstance(files, list) or not files:
        raise Bad("files must be a non-empty list")
    seen = []
    for f in files:
        if not isinstance(f, dict) or set(f) != {"root", "path",
                                                 "size", "sha256"}:
            raise Bad("file entry keys invalid")
        if not is_int(f["root"]) or not 0 <= f["root"] < len(roots):
            raise Bad("file root index out of range")
        if not is_int(f["size"]) or f["size"] < 0:
            raise Bad("file size invalid")
        if not isinstance(f["sha256"], str) or not SHA256.match(f["sha256"]):
            raise Bad("file sha256 is not 64 lowercase hex")
        p = f["path"]
        if not isinstance(p, str) or not p or p.startswith("/") or \
                "\\" in p or "//" in p:
            raise Bad("file path is not relative POSIX")
        parts = p.split("/")
        if any(c in ("", ".", "..", ".git", "__pycache__") for c in parts):
            raise Bad("file path has unsafe/skipped component")
        if secret_name(parts[-1]):
            raise Bad("secret-shaped file in manifest (name withheld)")
        seen.append((f["root"], p))
    if seen != sorted(seen) or len(set(seen)) != len(seen):
        raise Bad("files not strictly sorted/unique by (root, path)")
    if m["file_count"] != len(files) or not is_int(m["file_count"]):
        raise Bad("file_count != len(files)")
    total = sum(f["size"] for f in files)
    if m["total_bytes"] != total or not is_int(m["total_bytes"]):
        raise Bad("total_bytes != sum of file sizes")
    if m["parts"] != part_plan(files, cap):
        raise Bad("parts[] != recomputed greedy plan for cap")
    return (f"valid: {len(files)} files, {total} bytes, "
            f"{len(m['parts'])} parts, {len(roots)} roots, "
            f"source {m['source_label']}")


def load(path):
    def no_dupes(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise Bad(f"duplicate JSON key: {k}")
            obj[k] = v
        return obj
    try:
        text = pathlib.Path(path).read_text()
    except OSError as e:
        raise Bad(f"cannot read manifest: {e.strerror}")
    try:
        return json.loads(text, object_pairs_hook=no_dupes)
    except json.JSONDecodeError as e:
        raise Bad(f"malformed JSON: {e.msg} at line {e.lineno}")


def good_manifest():
    def f(root, path, size, ch):
        return {"root": root, "path": path, "size": size,
                "sha256": hashlib.sha256(ch * size).hexdigest()}
    files = [f(0, "a.bin", 60, b"a"), f(0, "big.bin", 250, b"c"),
             f(1, "sub/b.bin", 60, b"b")]
    return {"schema": 1, "kind": "cache-reexport-manifest",
            "dry_run": True, "label": "proved-synthetic",
            "source_label": "[Colab 2-core]", "build_ref": "abc1234",
            "compiler_commit": "01736db1", "green_evidence": "BAZEL_EXIT:0",
            "roots": ["bazel-disk-cache", "bazel-repo-cache"],
            "file_count": 3, "total_bytes": 370,
            "excluded_counts": {"secret_excluded": 0, "symlink_skipped": 1,
                                "dir_skipped": 0, "other_skipped": 0},
            "max_part_bytes": 100,
            "parts": part_plan(files, 100), "files": files}


def self_test():
    imports = [ln.split()[1].split(".")[0]
               for ln in pathlib.Path(__file__).read_text().splitlines()
               if ln.startswith(("import ", "from "))]
    for banned in ("socket", "urllib", "http", "subprocess", "requests"):
        assert banned not in imports, f"H5 banned import {banned}"
    good = good_manifest()
    assert validate(copy.deepcopy(good)).startswith("valid: 3 files, 370")

    def mut(fn):
        m = copy.deepcopy(good)
        fn(m)
        try:
            validate(m)
        except Bad:
            return
        raise AssertionError(f"mutation accepted: {fn.__name__}")

    cases = [
        lambda m: m.update(file_count=4),
        lambda m: m.update(total_bytes=371),
        lambda m: m["parts"][0].update(bytes=61),
        lambda m: m["parts"][1].update(oversize_single=False),
        lambda m: m.update(max_part_bytes=1000),
        lambda m: m["files"].reverse(),
        lambda m: m["files"].append(dict(m["files"][-1])),
        lambda m: m["files"][0].update(root=2),
        lambda m: m["files"][0].update(path="../escape.bin"),
        lambda m: m["files"][0].update(path="/abs.bin"),
        lambda m: m["files"][0].update(path="a\\b.bin"),
        lambda m: m["files"][0].update(path="api_token.txt"),
        lambda m: m["files"][0].update(path=".git/config"),
        lambda m: m.update(schema=2),
        lambda m: m.update(kind="other"),
        lambda m: m.update(dry_run=False),
        lambda m: m.update(extra=1),
        lambda m: m["files"][0].update(sha256="A" * 64),
        lambda m: m["files"][0].update(size=True),
        lambda m: m["excluded_counts"].update(secret_excluded=-1),
        lambda m: m["excluded_counts"].pop("dir_skipped"),
        lambda m: m.update(api_token="planted"),
        lambda m: m.update(green_evidence="https://x.example/run"),
        lambda m: m.update(build_ref=""),
        lambda m: m.update(compiler_commit=None),
        lambda m: m.update(source_label="[VM]"),
        lambda m: m.update(roots=[]),
        lambda m: m.update(files=[]),
    ]
    for i, fn in enumerate(cases):
        fn.__name__ = f"case{i}"
        mut(fn)
    # secret name must not be echoed (H3)
    m = copy.deepcopy(good)
    m["files"][0]["path"] = "api_token.txt"
    try:
        validate(m)
    except Bad as e:
        assert "api_token" not in str(e)
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "manifest.json"
        p.write_text(json.dumps(good, indent=2, sort_keys=True) + "\n")
        before = hashlib.sha256(p.read_bytes()).hexdigest()
        out1, out2 = validate(load(p)), validate(load(p))
        assert out1 == out2, "H6 determinism"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == before, "H6 mutated"
        p.write_text('{"schema": 1, "schema": 1}')
        for bad_path, text in ((p, None),
                               (pathlib.Path(td) / "missing.json", None)):
            try:
                validate(load(bad_path))
            except Bad:
                pass
            else:
                raise AssertionError("H5 dupe/missing accepted")
        p.write_text("{not json")
        try:
            load(p)
        except Bad:
            pass
        else:
            raise AssertionError("H5 malformed accepted")
    print(f"self-test OK: H1 valid passes, H2/H3/H4 {len(cases)} mutations "
          "rejected, H5 fail-closed/no-egress, H6 read-only deterministic "
          "[VM synthetic]")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", nargs="?")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.manifest:
        ap.error("MANIFEST.json required (or --self-test)")
    low = args.manifest.lower()
    if "://" in low or ".google.com" in low:
        print("error: URL arguments are not accepted (dry, local file only)",
              file=sys.stderr)
        return 1
    try:
        print(validate(load(args.manifest)))
    except Bad as e:
        print(f"invalid: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
