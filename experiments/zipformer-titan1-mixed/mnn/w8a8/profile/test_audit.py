import unittest

from audit import ExecSegment, Instruction, decode_instructions, resolve_ip


class AuditTests(unittest.TestCase):
    def setUp(self):
        # Nonzero pgoff and non-identity ELF file-offset-to-vaddr delta.
        self.segment = ExecSegment(0x2200, 0x102200, 0x8000)

    def test_uses_mmap_file_offset_and_exec_segment(self):
        vaddr = resolve_ip(0x70006678, 0x70004000, 0x7000C000, 0x4000,
                           [self.segment], 0x106678)
        self.assertEqual(vaddr, 0x106678)

    def test_no_approximate_or_wrong_mapping(self):
        valid = (0x70004000, 0x7000C000, 0x4000, [self.segment])
        self.assertIsNone(resolve_ip(0x70006678, *valid, 0x106674))
        self.assertIsNone(resolve_ip(0x70006679, *valid, 0x106679))
        self.assertIsNone(resolve_ip(0x7000C000, *valid, 0x10C000))
        self.assertIsNone(resolve_ip(0x7000B000, *valid, 0x10B000))

    def test_exact_aarch64_instruction_words_only(self):
        code = decode_instructions(iter([
            " 20c0c4: 4f80e068    \tsdot\tv8.4s, v3.16b, v0.4b[0]\n",
            " 20c0c8: 4e82a420    \tsmmla\tv0.4s, v1.16b, v2.16b\n",
            " 20c0cc: 4e411400    \tfadd\tv0.8h, v0.8h, v1.8h\n",
            " 20c0d0: 00000000    \t<unknown>\n",
        ]))
        self.assertEqual(code[0x20C0C4], Instruction("4f80e068", "sdot", "v8.4s, v3.16b, v0.4b[0]"))
        self.assertTrue(code[0x20C0C8].int8)
        self.assertFalse(code[0x20C0CC].int8)
        self.assertNotIn(0x20C0C6, code)
        self.assertNotIn(0x20C0D0, code)


if __name__ == "__main__":
    unittest.main()
