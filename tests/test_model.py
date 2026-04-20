import unittest

class TestModel(unittest.TestCase):
    def test_unet_import(self):
        from src.model.unet import build_unet
        self.assertTrue(callable(build_unet))

if __name__ == '__main__':
    unittest.main()
