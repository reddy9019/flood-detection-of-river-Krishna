import unittest

class TestFeatures(unittest.TestCase):
    def test_backscatter_import(self):
        from src.features.backscatter import compute_backscatter_difference
        self.assertTrue(callable(compute_backscatter_difference))

if __name__ == '__main__':
    unittest.main()
