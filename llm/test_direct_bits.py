"""Independent integer check of the bit-plane identity for ORIGAMI6.

Run with python -m unittest discover -s llm -v. This is a math test,
not a compiled kernel or a measurement of full-model inference.
"""
import random
import unittest


def scalar(payload, width, k):
    """Reference layout from the portable code() in v6/decode.cpp."""
    if width == 8:
        return payload[k] - 128
    if width == 3:
        low = (payload[k % 16] >> (2 * (k // 16))) & 3
        return low + 4 * ((payload[16 + k // 8] >> (k % 8)) & 1) - 4
    low = (payload[k % 32] >> (4 * (k // 32))) & 15
    if width == 4:
        return low - 8
    return low + 16 * ((payload[32 + k % 16] >> (2 * (k // 16))) & 3) - 32


def bit(payload, width, k, plane):
    if width == 8:
        return (payload[k] >> plane) & 1
    if width == 3 and plane == 2:
        return (payload[16 + k // 8] >> (k % 8)) & 1
    if width == 3 or plane >= 4:
        offset = 32 if width == 6 else 0
        return (payload[offset + k % 16] >> (2 * (k // 16) + plane % 2)) & 1
    return (payload[k % 32] >> (4 * (k // 32) + plane)) & 1


def direct_dot(payload, width, x):
    if width not in (3, 4, 6, 8) or len(payload) != 8 * width or len(x) != 64:
        raise ValueError("Invalid ORIGAMI6 block")
    total = -(1 << (width - 1)) * sum(x)
    for plane in range(width):
        partial = sum(v for k, v in enumerate(x) if bit(payload, width, k, plane))
        total += (1 << plane) * partial
    return total


class DirectBits(unittest.TestCase):
    def test_random_4000(self):
        rng = random.Random(44)
        for width in (3, 4, 6, 8):
            for _ in range(1000):
                payload = rng.randbytes(width * 8)
                x = [rng.randint(-500, 500) for _ in range(64)]
                ref = sum(scalar(payload, width, k) * v for k, v in enumerate(x))
                self.assertEqual(direct_dot(payload, width, x), ref)

    def test_edges(self):
        for width in (3, 4, 6, 8):
            for byte, code in ((0, -(1 << (width - 1))), (255, (1 << (width - 1)) - 1)):
                payload = bytes([byte]) * (8 * width)
                self.assertEqual(direct_dot(payload, width, [1] * 64), code * 64)
                self.assertEqual(direct_dot(payload, width, [1, -1] * 32), 0)
                with self.assertRaises(ValueError):
                    direct_dot(payload[:-1], width, [1] * 64)


if __name__ == "__main__":
    unittest.main()
