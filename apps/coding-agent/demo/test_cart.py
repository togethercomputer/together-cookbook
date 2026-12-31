import unittest

from cart import total


class TotalTest(unittest.TestCase):
    def test_no_discount(self):
        self.assertEqual(total([10, 20]), 30)

    def test_discount(self):
        self.assertEqual(total([10, 20], discount=10), 27)


if __name__ == "__main__":
    unittest.main()
