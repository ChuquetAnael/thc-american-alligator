"""Write an RGBA image as a DXT5 (BC3) .dds without mipmaps, like the game's GUI icons, or an opaque image as DXT1
(BC1, encode_dxt1 / --dxt1), like the HunterMate clue identification icons.

Colour blocks use the two endpoint colours of each 4x4 block (min/max by luminance) with 2-bit indices; alpha
blocks use the 8-value interpolation between the block's min and max alpha with 3-bit indices.
usage: python dds_dxt5.py in.png out.dds [--dxt1]
"""
import struct, sys
import numpy as np
from PIL import Image


def rgb565(c):
    r, g, b = (int(v) for v in c[:3])
    return (r >> 3) << 11 | (g >> 2) << 5 | (b >> 3)


def unpack565(v):
    return np.array([(v >> 11 & 31) * 255 / 31, (v >> 5 & 63) * 255 / 63, (v & 31) * 255 / 31])


def colour_block(blk):
    """4-colour DXT block (c0 > c1) of 16 RGB(A) pixels."""
    lum = blk[:, :3] @ np.array([0.299, 0.587, 0.114])
    c0, c1 = rgb565(blk[lum.argmax()]), rgb565(blk[lum.argmin()])
    if c0 < c1:
        c0, c1 = c1, c0
    p0, p1 = unpack565(c0), unpack565(c1)
    cpal = [p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3]
    cbits = 0
    for i, px in enumerate(blk[:, :3]):
        k = 0 if c0 == c1 else int(np.argmin([np.sum((px - c) ** 2) for c in cpal]))
        cbits |= k << (2 * i)
    return struct.pack('<HHI', c0, c1, cbits)


def header(w, h, size, fourcc):
    out = struct.pack('<4s7I44s', b'DDS ', 124, 0x81007, h, w, size, 0, 0, b'\0' * 44)
    out += struct.pack('<2I4s5I', 32, 4, fourcc, 0, 0, 0, 0, 0)
    return out + struct.pack('<5I', 0x1000, 0, 0, 0, 0)


def encode(img):
    a = np.asarray(img.convert('RGBA'), dtype=np.float64)
    h, w = a.shape[:2]
    assert h % 4 == 0 and w % 4 == 0
    out = bytearray()
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            blk = a[by:by + 4, bx:bx + 4].reshape(16, 4)
            # alpha
            a0, a1 = int(blk[:, 3].max()), int(blk[:, 3].min())
            if a0 == a1:
                pal = [a0] * 8
            else:
                pal = [a0, a1] + [((7 - i) * a0 + i * a1) / 7 for i in range(1, 7)]
            idx = [int(np.argmin([abs(v - p) for p in pal])) for v in blk[:, 3]]
            bits = 0
            for i, k in enumerate(idx):
                bits |= k << (3 * i)
            out += bytes([a0, a1]) + bits.to_bytes(6, 'little')
            out += colour_block(blk)
    return header(w, h, len(out), b'DXT5') + bytes(out)


def encode_dxt1(img):
    """Opaque DXT1 (alpha ignored)."""
    a = np.asarray(img.convert('RGB'), dtype=np.float64)
    h, w = a.shape[:2]
    assert h % 4 == 0 and w % 4 == 0
    out = bytearray()
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            out += colour_block(a[by:by + 4, bx:bx + 4].reshape(16, 3))
    return header(w, h, len(out), b'DXT1') + bytes(out)


if __name__ == '__main__':
    enc = encode_dxt1 if '--dxt1' in sys.argv else encode
    open(sys.argv[2], 'wb').write(enc(Image.open(sys.argv[1])))


def encode_dxt1_mips(img):
    """Opaque DXT1 with a full mip chain (down to 1x1), like the game's model textures (Pillow's BC1 encoder per
    level, header mip count set)."""
    import io
    img = img.convert('RGB')
    w, h = img.size
    levels, body = 0, bytearray()
    while True:
        buf = io.BytesIO()
        img.save(buf, 'DDS', pixel_format='DXT1')
        body += buf.getvalue()[128:]
        levels += 1
        if img.size == (1, 1):
            break
        img = img.resize((max(1, img.size[0] // 2), max(1, img.size[1] // 2)), Image.LANCZOS)
    head = bytearray(header(w, h, max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8, b'DXT1'))
    struct.pack_into('<I', head, 8, 0x81007 | 0x20000)      # DDSD_MIPMAPCOUNT
    struct.pack_into('<I', head, 28, levels)
    struct.pack_into('<I', head, 108, 0x1000 | 0x400008)    # TEXTURE | MIPMAP | COMPLEX
    return bytes(head) + bytes(body)
