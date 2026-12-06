#!/usr/bin/env python3
"""
moyoung_face.py - pack/unpack 'new' Mo Young / Da Fit binary watch faces (.bin).

Python port of david47k/extrathundertool (GPL-2.0-or-later), so this file is
GPL-2.0-or-later too. Needs: Pillow.

  python moyoung_face.py unpack face.bin  [folder]   -> folder/watchface.json + PNGs
  python moyoung_face.py pack   folder    out.bin    -> rebuilt .bin
  python moyoung_face.py info   face.bin
  python moyoung_face.py selftest face.bin           -> unpack/pack/compare

Edit the PNGs (same or different size) and/or watchface.json, then pack.
Image format on the watch: ARGB8565 (8-bit alpha + RGB565), row-RLE compressed.
Unpacking was checked on real MOY-7BF4 faces. 'pack' rearranges the file and has
NOT been tried on a watch; editor.html changes the original in place instead.
"""
import hashlib
import json
import os
import struct
import sys

from PIL import Image


# ---------------------------------------------------------------- helpers
def u16(b, o): return struct.unpack_from('<H', b, o)[0]
def u32(b, o): return struct.unpack_from('<I', b, o)[0]


def pad4(b: bytearray) -> bytearray:
    b += b'\xff' * (-len(b) % 4)
    return b


# ---------------------------------------------------------------- pixels
def decode_rle(raw: bytes, w: int, h: int) -> bytes:
    """header(h*4) + rle data  ->  ARGB8565 bytes (w*h*3)."""
    out = bytearray()
    for y in range(h):
        lo = u16(raw, y * 4)
        hi = u16(raw, y * 4 + 2)
        off = lo + ((hi & 0x1F) << 16)
        size = hi >> 5
        row = raw[off:off + size]
        i = 0
        row_out = bytearray()
        while i < len(row):
            cmd = row[i]
            i += 1
            if cmd & 0x80:
                row_out += row[i:i + 3] * (cmd & 0x7F)
                i += 3
            else:
                n = cmd * 3
                row_out += row[i:i + n]
                i += n
        if len(row_out) != w * 3:
            raise ValueError(f"row {y}: decoded {len(row_out)} bytes, expected {w * 3}")
        out += row_out
    return bytes(out)


def _encode_row(row: bytes) -> bytes:
    """Port of the OEM-style row encoder from extrathundertool."""
    rw = len(row)
    out = bytearray()
    off = 0
    px = lambda o: row[o:o + 3]
    while off <= rw - 9:
        a, b, c = px(off), px(off + 3), px(off + 6)
        if a == b == c:
            rp, cnt = a, 2
            off += 6
            p = px(off)
            while cnt < 127 and rp == p:
                cnt += 1
                off += 3
                if off > rw - 3:
                    break
                p = px(off)
            out.append(0x80 | cnt)
            out += rp
        else:
            start, cnt = off, 0
            while cnt < 127 and not (a == b == c):
                cnt += 1
                off += 3
                if off > rw - 9:
                    while off < rw:
                        if cnt == 127:
                            out.append(cnt)
                            out += row[start:off]
                            cnt, start = 0, off
                        cnt += 1
                        off += 3
                    break
                a, b, c = px(off), px(off + 3), px(off + 6)
            out.append(cnt)
            out += row[start:off]
    count = (rw - off) // 3
    if count > 0:
        out.append(count)
        out += row[off:rw]
    return bytes(out)


def encode_rle(px: bytes, w: int, h: int) -> bytes:
    """ARGB8565 bytes -> header(h*4) + rle data."""
    header = bytearray()
    data = bytearray()
    dest = h * 4
    for y in range(h):
        r = _encode_row(px[y * w * 3:(y + 1) * w * 3])
        if len(r) > 0x7FF:
            raise ValueError(f"row {y} compresses to {len(r)} bytes (max 2047); image too complex/wide")
        if dest > 0x1FFFFF:
            raise ValueError("image data too big")
        header += struct.pack('<HH', dest & 0xFFFF, ((len(r) << 5) | (dest >> 16)) & 0xFFFF)
        data += r
        dest += len(r)
    return bytes(header + data)


def argb8565_to_png(px: bytes, w: int, h: int, path: str):
    buf = bytearray(w * h * 4)
    for i in range(w * h):
        a, hi, lo = px[i * 3], px[i * 3 + 1], px[i * 3 + 2]
        p = (hi << 8) | lo
        r5, g6, b5 = p >> 11, (p >> 5) & 0x3F, p & 0x1F
        buf[i * 4:i * 4 + 4] = bytes(((r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2), a))
    Image.frombytes('RGBA', (w, h), bytes(buf)).save(path)


def png_to_argb8565(path: str):
    im = Image.open(path).convert('RGBA')
    w, h = im.size
    src = im.tobytes()
    out = bytearray(w * h * 3)
    for i in range(w * h):
        r, g, b, a = src[i * 4:i * 4 + 4]
        p = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
        out[i * 3:i * 3 + 3] = bytes((a, p >> 8, p & 0xFF))
    return bytes(out), w, h


# ---------------------------------------------------------------- layouts
# token: ('u8'|'u16'|'u32', name) | ('bytes', n, name) | ('u16a', n, name)
#        ('img', name) | ('imgs', n, name)        (an img header is 8 bytes: offset u32, w u16, h u16)
_NUM = lambda unk: [('u8', 'digit_set'), ('u8', 'align'), ('u16', 'x'), ('u16', 'y'), ('bytes', unk, 'unknown')]

ELEMENTS = {   # id: (name, layout or callable(bin, body_offset))
    0:  ('image',          [('u16', 'x'), ('u16', 'y'), ('img', 'img')]),
    2:  ('time_num',       [('bytes', 4, 'digit_sets'), ('u16a', 8, 'xys'), ('bytes', 12, 'unknown')]),
    4:  ('day_name',       [('u8', 'n_type'), ('u16', 'x'), ('u16', 'y'), ('imgs', 7, 'imgs')]),
    5:  ('battery_fill',   [('u16', 'x'), ('u16', 'y'), ('img', 'img'), ('u8', 'x1'), ('u8', 'y1'),
                            ('u8', 'x2'), ('u8', 'y2'), ('u32', 'unknown0'), ('u32', 'unknown1'),
                            ('img', 'img1'), ('img', 'img2')]),
    6:  ('heart_rate_num', _NUM(18)),
    7:  ('steps_num',      _NUM(18)),
    9:  ('kcal_num',       lambda b, o: _NUM(9 if b[o + 15] == 1 else 11)),
    14: ('month_name',     [('u16', 'x'), ('u16', 'y'), ('imgs', 12, 'imgs')]),
    20: ('unknown20',      [('bytes', 5, 'unknown'), ('imgs', 2, 'imgs')]),
    10: ('time_hand',      [('u8', 'h_type'), ('u16', 'unknown_x'), ('u16', 'unknown_y'), ('img', 'img'),
                            ('u16', 'x'), ('u16', 'y')]),
    13: ('day_num',        [('u8', 'digit_set'), ('u8', 'align'), ('u16a', 4, 'xys')]),
    15: ('month_num',      [('u8', 'digit_set'), ('u8', 'align'), ('u16a', 4, 'xys')]),
    18: ('bar_display',    lambda b, o: [('u8', 'b_type'), ('u8', 'count'), ('u16', 'x'), ('u16', 'y'),
                                         ('imgs', b[o + 1], 'imgs')]),
    27: ('weather',        lambda b, o: [('u8', 'count'), ('u16', 'x'), ('u16', 'y'), ('imgs', b[o], 'imgs')]),
    29: ('unknown29',      [('u8', 'unknown')]),
    35: ('dash',           [('img', 'img')]),
}
NAME_TO_ID = {v[0]: k for k, v in ELEMENTS.items()}
COUNTED = {'bar_display', 'weather'}   # 'count' is recomputed from len(imgs) when packing


def _tok_size(t):
    k = t[0]
    return {'u8': 1, 'u16': 2, 'u32': 4, 'img': 8}.get(k) or \
        {'bytes': t[1], 'u16a': t[1] * 2, 'imgs': t[1] * 8}[k]


# ---------------------------------------------------------------- model
class ImgRef:
    def __init__(self, raw, w, h, plain=False):
        self.raw, self.w, self.h, self.plain = raw, w, h, plain

    @staticmethod
    def from_owh(b, o, plain=False):
        off, w, h = u32(b, o), u16(b, o + 4), u16(b, o + 6)
        if plain:  # the 'dash' image is stored uncompressed, with no row table
            return ImgRef(bytes(b[off:off + w * h * 3]), w, h, True)
        last = off + h * 4 - 4
        lo, ls = u16(b, last), u16(b, last + 2)
        total = lo + ((ls & 0x1F) << 16) + (ls >> 5)
        return ImgRef(bytes(b[off:off + total]), w, h)


class Writer:
    def __init__(self, start):
        self.blob = bytearray()
        self.off = start

    def add(self, raw: bytes, w: int, h: int) -> bytes:
        hdr = struct.pack('<IHH', self.off, w, h)
        chunk = pad4(bytearray(raw))
        self.blob += chunk
        self.off += len(chunk)
        return hdr


# ---------------------------------------------------------------- unpack
def parse(bin_: bytes):
    face = {
        'format': 'moyoung-new-face',
        'api_ver': u16(bin_, 0),
        'unknown': u16(bin_, 2),
        '_preview': ImgRef.from_owh(bin_, 4),
        '_digits': [],
        '_elements': [],
    }
    d_off, e_off = u16(bin_, 12), u16(bin_, 14)
    if d_off:
        if u16(bin_, d_off) != 0x0101:
            print(f"WARNING: unusual digits section start 0x{u16(bin_, d_off):04X}")
        o, n = d_off + 2, 0
        while o < e_off:
            if bin_[o] != n:
                raise ValueError("digit set index mismatch")
            imgs = [ImgRef.from_owh(bin_, o + 1 + 8 * i) for i in range(10)]
            face['_digits'].append({'unknown': u16(bin_, o + 81), 'imgs': imgs})
            o += 83
            n += 1
    o = e_off
    while bin_[o] != 0:
        eid = bin_[o + 1]
        if eid not in ELEMENTS:
            raise ValueError(f"unknown element type {eid} at offset {o}")
        name, layout = ELEMENTS[eid]
        body = o + 2
        if callable(layout):
            layout = layout(bin_, body)
        el, p = {'type': name}, body
        for t in layout:
            k = t[0]
            if k == 'u8':    el[t[1]] = bin_[p]
            elif k == 'u16': el[t[1]] = u16(bin_, p)
            elif k == 'u32': el[t[1]] = u32(bin_, p)
            elif k == 'bytes': el[t[2]] = bytes(bin_[p:p + t[1]]).hex()
            elif k == 'u16a': el[t[2]] = [u16(bin_, p + 2 * i) for i in range(t[1])]
            elif k == 'img': el['_' + t[1]] = ImgRef.from_owh(bin_, p, eid == 35)
            elif k == 'imgs': el['_' + t[2]] = [ImgRef.from_owh(bin_, p + 8 * i) for i in range(t[1])]
            p += _tok_size(t)
        face['_elements'].append(el)
        o = p
    return face


def _save_img(ref: ImgRef, folder, fname, blobs):
    if ref.plain:
        return {'raw': ref.raw.hex(), 'w': ref.w, 'h': ref.h}
    px = decode_rle(ref.raw, ref.w, ref.h)
    argb8565_to_png(px, ref.w, ref.h, os.path.join(folder, fname))
    with open(os.path.join(blobs, fname + '.rle'), 'wb') as f:
        f.write(ref.raw)
    return {'file': fname, 'sha1': hashlib.sha1(px).hexdigest()}


def unpack(bin_path, folder):
    with open(bin_path, 'rb') as f:
        face = parse(f.read())
    os.makedirs(folder, exist_ok=True)
    blobs = os.path.join(folder, '.blobs')
    os.makedirs(blobs, exist_ok=True)
    save = lambda ref, name: _save_img(ref, folder, name, blobs)

    out = {'format': face['format'], 'api_ver': face['api_ver'], 'unknown': face['unknown'],
           'preview': save(face['_preview'], 'preview.png'), 'digits': [], 'elements': []}
    for n, d in enumerate(face['_digits']):
        out['digits'].append({'unknown': d['unknown'],
                              'imgs': [save(r, f'digit_{n}_{i}.png') for i, r in enumerate(d['imgs'])]})
    for k, el in enumerate(face['_elements']):
        e = {}
        for key, val in el.items():
            if key.startswith('_'):
                nm = f"{el['type']}_{k}_{key[1:]}"
                e[key[1:]] = save(val, nm + '.png') if isinstance(val, ImgRef) else \
                    [save(r, f'{nm}_{i}.png') for i, r in enumerate(val)]
            else:
                e[key] = val
        out['elements'].append(e)
    with open(os.path.join(folder, 'watchface.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return out


# ---------------------------------------------------------------- pack
def _load_img(ref, folder):
    """-> (raw rle bytes, w, h). Reuses the original compressed blob if pixels are untouched."""
    if 'raw' in ref:
        return bytes.fromhex(ref['raw']), ref['w'], ref['h']
    px, w, h = png_to_argb8565(os.path.join(folder, ref['file']))
    blob = os.path.join(folder, '.blobs', ref['file'] + '.rle')
    if ref.get('sha1') == hashlib.sha1(px).hexdigest() and os.path.exists(blob):
        with open(blob, 'rb') as f:
            return f.read(), w, h
    raw = encode_rle(px, w, h)
    assert decode_rle(raw, w, h) == px, "internal error: RLE roundtrip failed"
    return raw, w, h


def pack(folder, out_path):
    with open(os.path.join(folder, 'watchface.json')) as f:
        face = json.load(f)
    digits, elements = face.get('digits', []), face['elements']

    digits_hdr_size = 2 + 83 * len(digits) if digits else 0
    def layout_for(el):
        eid = NAME_TO_ID[el['type']]
        lay = ELEMENTS[eid][1]
        if el['type'] == 'kcal_num':
            lay = _NUM(len(el['unknown']) // 2)
        elif callable(lay):
            n = len(el['imgs'])
            fake = bytearray(8)
            if el['type'] == 'bar_display': fake[1] = n
            else: fake[0] = n
            lay = lay(fake, 0)
        return eid, lay
    layouts = [layout_for(el) for el in elements]
    total = 16 + digits_hdr_size + sum(2 + sum(_tok_size(t) for t in lay) for _, lay in layouts) + 2
    align = -total % 4
    w = Writer(total + align)

    ehdr = bytearray()
    for el, (eid, lay) in zip(elements, layouts):
        ehdr += bytes((1, eid))
        for t in lay:
            k = t[0]
            if k == 'u8':
                v = len(el['imgs']) if (el['type'] in COUNTED and t[1] == 'count') else el[t[1]]
                ehdr += bytes((v,))
            elif k == 'u16': ehdr += struct.pack('<H', el[t[1]])
            elif k == 'u32': ehdr += struct.pack('<I', el[t[1]])
            elif k == 'bytes': ehdr += bytes.fromhex(el[t[2]])
            elif k == 'u16a': ehdr += struct.pack(f'<{t[1]}H', *el[t[2]])
            elif k == 'img': ehdr += w.add(*_load_img(el[t[1]], folder))
            elif k == 'imgs':
                for r in el[t[2]]:
                    ehdr += w.add(*_load_img(r, folder))
    ehdr += b'\x00\x00'

    dhdr = bytearray()
    if digits:
        dhdr += struct.pack('<H', 0x0101)
        for n, d in enumerate(digits):
            if len(d['imgs']) != 10:
                raise ValueError("each digit set needs exactly 10 images")
            dhdr.append(n)
            for r in d['imgs']:
                dhdr += w.add(*_load_img(r, folder))
            dhdr += struct.pack('<H', d['unknown'])

    praw, pw, ph = _load_img(face['preview'], folder)
    preview_off = w.off
    w.add(praw, pw, ph)

    head = struct.pack('<HHIHHHH', face['api_ver'], face['unknown'], preview_off, pw, ph,
                       16 if digits else 0, 16 + digits_hdr_size)
    data = bytes(head) + bytes(dhdr) + bytes(ehdr)
    assert len(data) == total, (len(data), total)
    data += b'\x00' * align + bytes(w.blob)
    with open(out_path, 'wb') as f:
        f.write(data)
    return data


# ---------------------------------------------------------------- CLI
def info(bin_path):
    with open(bin_path, 'rb') as f:
        face = parse(f.read())
    print(f"api_ver={face['api_ver']} preview={face['_preview'].w}x{face['_preview'].h} "
          f"digit_sets={len(face['_digits'])}")
    for el in face['_elements']:
        extra = {k: v for k, v in el.items() if k in ('x', 'y')}
        print(f"  {el['type']:<15}", extra)


def selftest(bin_path):
    import shutil, tempfile
    d = tempfile.mkdtemp()
    orig = open(bin_path, 'rb').read()
    unpack(bin_path, d)
    new = pack(d, os.path.join(d, 'out.bin'))
    print("byte-identical:", new == orig, f"(orig {len(orig)} B, new {len(new)} B)")
    a, b = parse(orig), parse(new)
    same = (a['api_ver'], a['unknown']) == (b['api_ver'], b['unknown']) and \
        len(a['_elements']) == len(b['_elements'])
    print("same structure:", same)
    # force full re-encode (ignore cached blobs) and compare pixels
    shutil.rmtree(os.path.join(d, '.blobs'))
    new2 = pack(d, os.path.join(d, 'out2.bin'))
    c = parse(new2)
    ok = all(x.raw == y.raw if x.plain else decode_rle(x.raw, x.w, x.h) == decode_rle(y.raw, y.w, y.h)
             for x, y in zip(_all_imgs(a), _all_imgs(c)))
    print("re-encoded pixels identical:", ok, f"(re-encoded size {len(new2)} B)")
    shutil.rmtree(d)


def _all_imgs(face):
    yield face['_preview']
    for d in face['_digits']:
        yield from d['imgs']
    for el in face['_elements']:
        for k, v in el.items():
            if k.startswith('_'):
                yield from (v if isinstance(v, list) else [v])


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == 'unpack':
        unpack(a[1], a[2] if len(a) > 2 else 'dump')
    elif len(a) >= 3 and a[0] == 'pack':
        pack(a[1], a[2])
    elif len(a) == 2 and a[0] == 'info':
        info(a[1])
    elif len(a) == 2 and a[0] == 'selftest':
        selftest(a[1])
    else:
        print(__doc__)
