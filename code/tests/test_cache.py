import pytest
import numpy as np
import tempfile
from utils.cache import UnifiedCache

class MockModel:
    def __init__(self, val=1.0):
        self.val = val
    def save(self, path, history=None):
        np.savez_compressed(path, val=self.val, history=np.array(history if history else []))
    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        model = cls(val=float(data['val']))
        return model, data['history'].tolist()

def test_unified_cache_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = UnifiedCache(base_dir=tmpdir)
        X = np.random.randn(10, 5)
        Y = np.random.randint(0, 2, size=(10, 2))
        cache.save_dataset("test_ds", X=X, Y=Y)
        loaded = cache.load_dataset("test_ds")
        np.testing.assert_array_equal(loaded["X"], X)
        np.testing.assert_array_equal(loaded["Y"], Y)
