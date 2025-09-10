
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import yaml

@dataclass
class Config:
    seed: int
    data: Dict[str, Any]
    features: Dict[str, Any]
    training: Dict[str, Any]
    evaluation: Dict[str, Any]
    artifacts: Dict[str, Any]

def load_config(path: str) -> Config:
    with open(path, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f)
    return Config(**d)
