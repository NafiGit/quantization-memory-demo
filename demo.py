"""Stdlib-only demo of weight memory: fp16 vs int8 vs int4 (symmetric, per group)."""
import random
import struct

N = 4096
GROUP = 64


def make_weights(n=N, seed=0):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 0.02) for _ in range(n)]


def pack_fp16(values):
    return struct.pack(f"<{len(values)}e", *values)


def unpack_fp16(data):
    return list(struct.unpack(f"<{len(data) // 2}e", data))


def _quantize(weights, qmax, group):
    """Return (integer codes, packed fp16 scales), one scale per group."""
    codes, scales = [], bytearray()
    for start in range(0, len(weights), group):
        chunk = weights[start:start + group]
        packed = pack_fp16([max(abs(w) for w in chunk) / qmax])
        scale = unpack_fp16(packed)[0]  # quantize with the scale as stored
        scales += packed
        for w in chunk:
            q = round(w / scale) if scale else 0
            codes.append(max(-qmax, min(qmax, q)))
    return codes, bytes(scales)


def quantize_int8(weights, group=GROUP):
    codes, scales = _quantize(weights, 127, group)
    return struct.pack(f"{len(codes)}b", *codes), scales


def dequantize_int8(data, scales, group=GROUP):
    codes = struct.unpack(f"{len(data)}b", data)
    s = unpack_fp16(scales)
    return [q * s[i // group] for i, q in enumerate(codes)]


def quantize_int4(weights, group=GROUP):
    """Pack two 4-bit two's complement codes per byte, low nibble first."""
    codes, scales = _quantize(weights, 7, group)
    if len(codes) % 2:
        codes.append(0)  # padding for odd lengths
    data = bytes((lo & 0xF) | ((hi & 0xF) << 4)
                 for lo, hi in zip(codes[::2], codes[1::2]))
    return data, scales


def dequantize_int4(data, scales, n, group=GROUP):
    s = unpack_fp16(scales)
    codes = []
    for byte in data:
        for nibble in (byte & 0xF, byte >> 4):
            codes.append(nibble - 16 if nibble >= 8 else nibble)
    return [q * s[i // group] for i, q in enumerate(codes[:n])]


def mse(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)


def max_abs_error(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def model_gb(params, bytes_per_param):
    """Weights-only size in decimal GB."""
    return params * bytes_per_param / 1e9


def run(n=N, seed=0):
    w = make_weights(n, seed)
    fp16 = pack_fp16(w)
    d8, s8 = quantize_int8(w)
    d4, s4 = quantize_int4(w)
    rows = [
        ("fp16", len(fp16), unpack_fp16(fp16)),
        ("int8", len(d8) + len(s8), dequantize_int8(d8, s8)),
        ("int4", len(d4) + len(s4), dequantize_int4(d4, s4, n)),
    ]
    return [
        {"name": name, "bytes": size, "bytes_per_param": size / n,
         "ratio": len(fp16) / size, "mse": mse(w, back),
         "max_err": max_abs_error(w, back)}
        for name, size, back in rows
    ]


def main():
    print(f"Demo: {N} pseudo weights, group size {GROUP} (sizes include scales)")
    print(f"{'format':<6} {'bytes':>6} {'B/param':>8} {'vs fp16':>8} "
          f"{'MSE':>10} {'max err':>10}")
    for r in run():
        print(f"{r['name']:<6} {r['bytes']:>6} {r['bytes_per_param']:>8.5f} "
              f"{r['ratio']:>7.2f}x {r['mse']:>10.3e} {r['max_err']:>10.3e}")

    print("\nModel size, weights only (decimal GB, ideal bytes/param, no scales)")
    print(f"{'params':<7} {'fp16':>6} {'int8':>6} {'int4':>6}")
    for billions in (1, 3, 7):
        sizes = [model_gb(billions * 10**9, b) for b in (2, 1, 0.5)]
        print(f"{str(billions) + 'B':<7} " + " ".join(f"{s:>6.1f}" for s in sizes))

    int4 = run()[2]["bytes_per_param"]
    print(f"\nNote: int4 with per-group fp16 scales is {int4:.5f} bytes/param here, "
          f"not 0.5 (7B: {model_gb(7 * 10**9, int4):.2f} GB).")
    print("A 4 GB card also needs room for the KV cache, activations and runtime "
          "overhead,\nso weights must be well under 4 GB. 7B at int4 is very tight "
          "and may not fit.")


if __name__ == "__main__":
    main()
