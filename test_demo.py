import unittest

import demo


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.w = demo.make_weights()
        self.d8, self.s8 = demo.quantize_int8(self.w)
        self.d4, self.s4 = demo.quantize_int4(self.w)

    def test_deterministic(self):
        self.assertEqual(self.w, demo.make_weights())
        self.assertEqual(len(self.w), 4096)

    def test_packed_lengths(self):
        self.assertEqual(len(demo.pack_fp16(self.w)), 8192)
        self.assertEqual((len(self.d8), len(self.s8)), (4096, 128))
        self.assertEqual((len(self.d4), len(self.s4)), (2048, 128))

    def check_bound(self, back, scales):
        # Half a step, plus a little for clipping when the fp16 scale rounds down.
        s = demo.unpack_fp16(scales)
        for i, (a, b) in enumerate(zip(self.w, back)):
            self.assertLessEqual(abs(a - b), 0.5625 * s[i // demo.GROUP])

    def test_int8_roundtrip(self):
        self.check_bound(demo.dequantize_int8(self.d8, self.s8), self.s8)

    def test_int4_roundtrip(self):
        self.check_bound(demo.dequantize_int4(self.d4, self.s4, 4096), self.s4)

    def test_fp16_roundtrip(self):
        back = demo.unpack_fp16(demo.pack_fp16(self.w))
        for a, b in zip(self.w, back):
            self.assertLessEqual(abs(a - b), abs(a) * 2**-11 + 2**-25)

    def test_int4_extremes_odd_length_and_zeros(self):
        w = [-7.0, 7.0, -1.0]
        d, s = demo.quantize_int4(w)
        self.assertEqual(len(d), 2)
        self.assertEqual(demo.dequantize_int4(d, s, 3), w)
        d, s = demo.quantize_int4([0.0] * 4)
        self.assertEqual(demo.dequantize_int4(d, s, 4), [0.0] * 4)

    def test_size_and_error_ordering(self):
        fp16, int8, int4 = demo.run()
        self.assertLess(int4["bytes"], int8["bytes"])
        self.assertLess(int8["bytes"], fp16["bytes"])
        self.assertGreater(int4["bytes_per_param"], 0.5)
        self.assertLess(fp16["mse"], int8["mse"])
        self.assertLess(int8["mse"], int4["mse"])

    def test_table_math(self):
        self.assertEqual(demo.model_gb(7 * 10**9, 2), 14.0)
        self.assertEqual(demo.model_gb(7 * 10**9, 0.5), 3.5)


if __name__ == "__main__":
    unittest.main()
