import unittest

class TestPreprocessing(unittest.TestCase):
    def test_mosaic_import(self):
        from src.preprocessing.mosaic import create_mosaic
        self.assertTrue(callable(create_mosaic))

if __name__ == '__main__':
    unittest.main()
