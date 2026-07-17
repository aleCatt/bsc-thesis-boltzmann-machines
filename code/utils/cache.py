"""
Unified caching utility for datasets, models, and metrics.
A single-file JSON registry avoids repeated filesystem checks on slow storage.
"""
import json
import numpy as np
from pathlib import Path

class UnifiedCache:
    def __init__(self, base_dir: str | Path = "cache"):
        self.base_dir = Path(base_dir)
        self.datasets_dir = self.base_dir / "datasets"
        self.models_dir = self.base_dir / "models"
        self.metrics_dir = self.base_dir / "metrics"
        self._create_directories()
        
        self.registry_path = self.base_dir / "registry.json"
        self.registry = {"datasets": {}, "models": {}, "metrics": {}}
        self._load_registry()

    def _create_directories(self) -> None:
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def _load_registry(self) -> None:
        """Load the registry, rebuilding it from the cache contents if missing or corrupt."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path, 'r') as f:
                    self.registry = json.load(f)
                return
            except Exception:
                pass

        self.registry = {"datasets": {}, "models": {}, "metrics": {}}
        
        if self.datasets_dir.exists():
            for f in self.datasets_dir.glob("*.npz"):
                self.registry["datasets"][f.stem] = True
                
        if self.models_dir.exists():
            for f in self.models_dir.glob("*.npz"):
                self.registry["models"][f.stem] = True
                
        if self.metrics_dir.exists():
            for f in self.metrics_dir.glob("*.json"):
                try:
                    with open(f, 'r') as m_f:
                        self.registry["metrics"][f.stem] = json.load(m_f)
                except Exception:
                    self.registry["metrics"][f.stem] = True
            for f in self.metrics_dir.glob("*.npz"):
                self.registry["metrics"][f.stem] = "npz_exists"
                
        self._save_registry()

    def _save_registry(self) -> None:
        try:
            with open(self.registry_path, 'w') as f:
                json.dump(self.registry, f, indent=2)
        except Exception:
            pass

    def get_dataset_path(self, name: str) -> Path:
        return self.datasets_dir / f"{name}.npz"

    def get_model_path(self, name: str) -> Path:
        return self.models_dir / f"{name}.npz"

    def get_metrics_path(self, name: str, ext: str = "json") -> Path:
        return self.metrics_dir / f"{name}.{ext}"

    def save_dataset(self, name: str, **kwargs) -> Path:
        path = self.get_dataset_path(name)
        np.savez_compressed(path, **kwargs)
        self.registry["datasets"][name] = True
        self._save_registry()
        return path

    def load_dataset(self, name: str) -> dict:
        path = self.get_dataset_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Dataset cache '{name}' not found at {path}")
        with np.load(path, allow_pickle=True) as data:
            return {k: data[k] for k in data.files}

    def save_model(self, name: str, model, history: dict | None = None) -> Path:
        path = self.get_model_path(name)
        model.save(str(path), history=history)
        self.registry["models"][name] = True
        self._save_registry()
        return path

    def load_model(self, model_class, name: str):
        if not self.registry["models"].get(name, False):
            path = self.get_model_path(name)
            if not path.exists():
                raise FileNotFoundError(f"Model cache '{name}' not found at {path}")
        path = self.get_model_path(name)
        return model_class.load(str(path))

    def save_metrics(self, name: str, metrics: dict, ext: str = "json") -> Path:
        path = self.get_metrics_path(name, ext)
        if ext == "json":
            with open(path, 'w') as f:
                json.dump(metrics, f, indent=2)
            self.registry["metrics"][name] = metrics
            self._save_registry()
        elif ext == "npz":
            converted = {k: np.array(v) for k, v in metrics.items()}
            np.savez_compressed(path, **converted)
            self.registry["metrics"][name] = "npz_exists"
            self._save_registry()
        return path

    def load_metrics(self, name: str, ext: str = "json") -> dict:
        if ext == "json" and name in self.registry["metrics"]:
            val = self.registry["metrics"][name]
            if isinstance(val, dict):
                return val

        path = self.get_metrics_path(name, ext)
        if not path.exists():
            raise FileNotFoundError(f"Metrics cache '{name}' not found at {path}")
        if ext == "json":
            with open(path, 'r') as f:
                data = json.load(f)
            self.registry["metrics"][name] = data
            self._save_registry()
            return data
        elif ext == "npz":
            with np.load(path, allow_pickle=True) as data:
                res = {}
                for k in data.files:
                    val = data[k]
                    res[k] = val.item() if val.ndim == 0 else val
                return res