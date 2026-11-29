"""lz-string (pieroxy) compress / decompress (16 bits per char) and the UTF16 variant, as used by the web client's
jStorage cache (server/served/localstorage_dump.json: the "missions" entry is a compress()ed JSON string).

usage: python lzstring_utf16.py <localstorage_dump.json> <key>     print the decompressed value of jStorage[key]
Checked on the real cache: compress_raw(decompress_raw(x)) == x.
"""
import json, sys


def _compress(uncompressed, bits_per_char, get_char_from_int):
    if uncompressed is None:
        return ''
    dictionary, to_create = {}, set()
    w = ''
    enlarge_in, dict_size, num_bits = 2, 3, 2
    data, data_val, data_pos = [], 0, 0

    def write_bits(n, value):
        nonlocal data_val, data_pos
        for _ in range(n):
            data_val = (data_val << 1) | (value & 1)
            if data_pos == bits_per_char - 1:
                data_pos = 0
                data.append(get_char_from_int(data_val))
                data_val = 0
            else:
                data_pos += 1
            value >>= 1

    def emit_w():
        nonlocal enlarge_in, num_bits
        if w in to_create:
            if ord(w[0]) < 256:
                write_bits(num_bits, 0)
                write_bits(8, ord(w[0]))
            else:
                write_bits(num_bits, 1)
                write_bits(16, ord(w[0]))
            enlarge_in -= 1
            if enlarge_in == 0:
                enlarge_in = 2 ** num_bits
                num_bits += 1
            to_create.discard(w)
        else:
            write_bits(num_bits, dictionary[w])
        enlarge_in -= 1
        if enlarge_in == 0:
            enlarge_in = 2 ** num_bits
            num_bits += 1

    for c in uncompressed:
        if c not in dictionary:
            dictionary[c] = dict_size
            dict_size += 1
            to_create.add(c)
        wc = w + c
        if wc in dictionary:
            w = wc
        else:
            emit_w()
            dictionary[wc] = dict_size
            dict_size += 1
            w = c
    if w != '':
        emit_w()
    write_bits(num_bits, 2)
    while True:
        data_val <<= 1
        if data_pos == bits_per_char - 1:
            data.append(get_char_from_int(data_val))
            break
        data_pos += 1
    return ''.join(data)


def compress_utf16(s):
    return _compress(s, 15, lambda a: chr(a + 32)) + ' '


def _decompress(length, reset_value, get_next_value):
    dictionary = {0: 0, 1: 1, 2: 2}
    enlarge_in, dict_size, num_bits = 4, 4, 3
    result = []
    data_val, data_pos, data_index = get_next_value(0), reset_value, 1

    def read_bits(n):
        nonlocal data_val, data_pos, data_index
        bits, power, maxpower = 0, 1, 2 ** n
        while power != maxpower:
            resb = data_val & data_pos
            data_pos >>= 1
            if data_pos == 0:
                data_pos = reset_value
                data_val = get_next_value(data_index)
                data_index += 1
            bits |= (1 if resb > 0 else 0) * power
            power <<= 1
        return bits

    nxt = read_bits(2)
    if nxt == 0:
        c = chr(read_bits(8))
    elif nxt == 1:
        c = chr(read_bits(16))
    else:
        return ''
    dictionary[3] = c
    w = c
    result.append(c)
    while True:
        if data_index > length:
            return ''
        c = read_bits(num_bits)
        if c == 0:
            dictionary[dict_size] = chr(read_bits(8))
            dict_size += 1
            c = dict_size - 1
            enlarge_in -= 1
        elif c == 1:
            dictionary[dict_size] = chr(read_bits(16))
            dict_size += 1
            c = dict_size - 1
            enlarge_in -= 1
        elif c == 2:
            return ''.join(result)
        if enlarge_in == 0:
            enlarge_in = 2 ** num_bits
            num_bits += 1
        if c in dictionary:
            entry = dictionary[c]
        elif c == dict_size:
            entry = w + w[0]
        else:
            return None
        result.append(entry)
        dictionary[dict_size] = w + entry[0]
        dict_size += 1
        enlarge_in -= 1
        w = entry
        if enlarge_in == 0:
            enlarge_in = 2 ** num_bits
            num_bits += 1


def decompress_utf16(s):
    return _decompress(len(s), 16384, lambda i: ord(s[i]) - 32)


def _units(s):
    """JavaScript string -> its UTF-16 code units (Python merges a surrogate pair read from JSON into one char)."""
    b = s.encode('utf-16-le', 'surrogatepass')
    return [b[i] | b[i + 1] << 8 for i in range(0, len(b), 2)]


def _from_units(units):
    return b''.join(u.to_bytes(2, 'little') for u in units).decode('utf-16-le', 'surrogatepass')


def compress_raw(s):
    """LZString.compress (16 bits per char): what jStorage keeps for the "missions" entry."""
    out = []
    _compress(s, 16, lambda a: out.append(a) or '')
    return _from_units(out)


def decompress_raw(s):
    u = _units(s)
    return _decompress(len(u), 32768, lambda i: u[i] if i < len(u) else 0)


if __name__ == '__main__':
    d = json.load(open(sys.argv[1], encoding='utf-8'))
    store = json.loads(d['jStorage'])
    print(decompress_raw(store[sys.argv[2]]))
