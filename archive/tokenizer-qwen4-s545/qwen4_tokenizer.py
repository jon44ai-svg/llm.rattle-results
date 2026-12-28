#!/usr/bin/env python3
"""s545 Qwen4 tokenizer candidate (synthetic contract, no download).

pre="qwen4" semantics per llama.cpp: QWEN35 pre-tokenizer pattern
(letter run includes \\p{M}) + ignore_merges whole-pretoken shortcut
+ merges-BPE fallback (merges may be absent). Strict fences where
llama.cpp is silent: duplicate/empty symbols reject, and a whole-
pretoken hit on a control/user_defined/unused/byte symbol is NOT
emitted (falls through to decomposition), preserving the shipped
invariant that encode() only produces normal/unknown ids.
"""
from __future__ import annotations

import unicodedata

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
ENCODABLE = (NORMAL, UNKNOWN)

WHITE_SPACE = frozenset(
    list(range(0x09, 0x0E)) + [0x20, 0x85, 0xA0, 0x1680]
    + list(range(0x2000, 0x200B)) + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)


class Qwen4TokError(ValueError):
    pass


def bytes_to_unicode() -> dict[int, str]:
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE2UNI = bytes_to_unicode()
UNI2BYTE = {v: k for k, v in BYTE2UNI.items()}


def byte_encode(text: str) -> str:
    return "".join(BYTE2UNI[b] for b in text.encode("utf-8"))


def _cat(ch: str) -> str:
    return unicodedata.category(ch)


def is_letter(ch: str) -> bool:
    return _cat(ch).startswith("L")


def is_mark(ch: str) -> bool:
    return _cat(ch).startswith("M")


def is_number(ch: str) -> bool:
    return _cat(ch).startswith("N")


def is_space(ch: str) -> bool:
    return ord(ch) in WHITE_SPACE


def _contraction_len(text: str, i: int) -> int:
    if text[i] != "'":
        return 0
    rest = text[i + 1:i + 3].lower()
    if len(rest) == 2 and rest in ("re", "ve", "ll"):
        return 3
    if rest[:1] in ("s", "t", "m", "d"):
        return 2
    return 0


def pretokenize_qwen35(text: str) -> list[str]:
    """Scanner for (?i:'s|'t|'re|'ve|'m|'ll|'d)
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}
    | ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    (qwen2 pattern with \\p{M} added to letter run and excluded
    from punctuation run; lone mark matches the letter alt)."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        start = i
        clen = _contraction_len(text, i)
        if clen:
            i += clen
        elif is_letter(text[i]) or is_mark(text[i]) or (
            text[i] not in "\r\n" and not is_number(text[i])
            and i + 1 < n and (is_letter(text[i + 1]) or is_mark(text[i + 1]))
        ):
            if not (is_letter(text[i]) or is_mark(text[i])):
                i += 1  # optional prefix char
            while i < n and (is_letter(text[i]) or is_mark(text[i])):
                i += 1
        elif is_number(text[i]):
            i += 1
        elif not is_space(text[i]) or (
            text[i] == " " and i + 1 < n and not is_space(text[i + 1])
            and not is_letter(text[i + 1]) and not is_mark(text[i + 1])
            and not is_number(text[i + 1])
        ):
            if text[i] == " ":
                i += 1
            while i < n and not is_space(text[i]) and not is_letter(text[i]) \
                    and not is_mark(text[i]) and not is_number(text[i]):
                i += 1
            while i < n and text[i] in "\r\n":
                i += 1
        else:
            run_end = i
            last_crlf = -1
            while run_end < n and is_space(text[run_end]):
                if text[run_end] in "\r\n":
                    last_crlf = run_end
                run_end += 1
            if last_crlf >= 0:
                i = last_crlf + 1
            elif run_end == n:
                i = run_end
            elif run_end - i >= 2:
                i = run_end - 1
            else:
                i = run_end
        if i <= start:
            raise Qwen4TokError(f"scanner made no progress at {start}")
        out.append(text[start:i])
    if "".join(out) != text:
        raise Qwen4TokError("scanner does not partition input")
    return out


class Qwen4Encoder:
    """ignore_merges=True is the qwen4 candidate; False is the
    merges-only A/B baseline (same scanner/vocab). merges=None
    models absent merges in the GGUF (accepted by s114)."""

    def __init__(self, symbols, kinds, merges=None, ignore_merges=True):
        if len(symbols) != len(kinds):
            raise Qwen4TokError("symbols/kinds length mismatch")
        self.symbols = list(symbols)
        self.kinds = list(kinds)
        self.ignore_merges = ignore_merges
        self.all_id: dict[str, int] = {}
        self.symbol_id: dict[str, int] = {}
        for i, (sym, kind) in enumerate(zip(symbols, kinds)):
            if not 1 <= kind <= 6:
                raise Qwen4TokError(f"bad token_type {kind} at id {i}")
            if sym == "":
                raise Qwen4TokError(f"empty symbol at id {i}")
            if sym in self.all_id:
                raise Qwen4TokError(
                    f"duplicate symbol {sym!r} ids {self.all_id[sym]},{i}")
            self.all_id[sym] = i
            if kind in ENCODABLE:
                self.symbol_id[sym] = i
        self.byte_id = []
        for b in range(256):
            sym = BYTE2UNI[b]
            if sym not in self.symbol_id:
                raise Qwen4TokError(f"missing byte symbol for byte {b}")
            self.byte_id.append(self.symbol_id[sym])
        self.pair_rank: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, pair in enumerate(merges or []):
            a, b = pair
            for part in (a, b, a + b):
                if part not in self.symbol_id:
                    raise Qwen4TokError(
                        f"merge {a!r}+{b!r}: {part!r} not encodable vocab")
            key = (self.symbol_id[a], self.symbol_id[b])
            if key in self.pair_rank:
                raise Qwen4TokError(f"duplicate merge {a!r}+{b!r}")
            self.pair_rank[key] = (rank, self.symbol_id[a + b])
        # whole-pretoken lookup keyed by raw piece bytes (symbol
        # decoded through UNI2BYTE); symbols with non-byte-unicode
        # chars can never spell a byte-encoded pre-token, skip them.
        # Avoids building the byte-unicode word string per pre-token
        # (first H6 miss measurement: 0.835x merges-only).
        self.raw_id: dict[bytes, int] = {}
        for sym, i in self.all_id.items():
            if all(ch in UNI2BYTE for ch in sym):
                self.raw_id[bytes(UNI2BYTE[ch] for ch in sym)] = i
        self.stats = {"hit": 0, "miss": 0, "kind_fenced": 0}

    def _bpe(self, piece: bytes) -> list[int]:
        ids = [self.byte_id[b] for b in piece]
        while len(ids) >= 2:
            best = None
            win = None
            for i in range(len(ids) - 1):
                hit = self.pair_rank.get((ids[i], ids[i + 1]))
                if hit and (best is None or hit[0] < best[0]):
                    best, win = hit, (ids[i], ids[i + 1])
            if best is None:
                break
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == win:
                    out.append(best[1])
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str) -> list[int]:
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as e:
            raise Qwen4TokError(f"invalid text for utf-8: {e}") from e
        out: list[int] = []
        for piece in pretokenize_qwen35(text):
            raw = piece.encode("utf-8")
            if self.ignore_merges:
                hit = self.raw_id.get(raw)
                if hit is not None and self.kinds[hit] in ENCODABLE:
                    self.stats["hit"] += 1
                    out.append(hit)
                    continue
                if hit is not None:
                    self.stats["kind_fenced"] += 1
                else:
                    self.stats["miss"] += 1
            out.extend(self._bpe(raw))
        return out

    def decode(self, ids) -> str:
        raw = bytearray()
        for i in ids:
            if not 0 <= i < len(self.symbols):
                raise Qwen4TokError(f"decode id out of range {i}")
            if self.kinds[i] not in ENCODABLE:
                raise Qwen4TokError(
                    f"decode non-encodable kind {self.kinds[i]} id {i}")
            for ch in self.symbols[i]:
                if ch not in UNI2BYTE:
                    raise Qwen4TokError(f"symbol id {i} not byte-unicode")
                raw.append(UNI2BYTE[ch])
        return bytes(raw).decode("utf-8")
