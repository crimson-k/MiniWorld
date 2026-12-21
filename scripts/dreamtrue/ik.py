"""Compatibility entry point. Use FK from commanded joints only."""
from pathlib import Path
import os
from fk import export

if __name__ == "__main__":
    export(Path(os.environ["data"]), os.environ["urdf"], Path(os.environ["dc"])/"fk")
