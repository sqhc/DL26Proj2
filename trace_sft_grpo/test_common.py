import unittest
from common import messages, parse_answer


class ProtocolTests(unittest.TestCase):
    def test_final_line(self):
        for text, expected in [('FINAL: 156', 156), ('Short reasoning\nFINAL: -12\n', -12),
                               ('FINAL: +7', 7), ('\nFINAL: 0\n\n', 0), ('final: 156', 156)]:
            self.assertEqual(parse_answer(text), expected)

    def test_invalid_outputs(self):
        for text in ['', '156', 'FINAL: 1234567', 'FINAL: -999999', 'FINAL: 1,567', 'FINAL: 1.0',
                     'FINAL: 6/2', 'The answer is FINAL: 3', 'FINAL: 3\nDone',
                     'FINAL: 2\nFINAL: 3', 'FINAL:\n3']:
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))

    def test_prompt_uses_expression_only(self):
        from starter.reward import messages as official_messages
        self.assertEqual(messages('43 - 17'), official_messages('43 - 17'))
        self.assertEqual(len(messages('43 - 17')), 1)


if __name__ == '__main__':
    unittest.main()
