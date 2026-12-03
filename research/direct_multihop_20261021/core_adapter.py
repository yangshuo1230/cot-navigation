"""Reuse the verified pure-Direct math; do not edit the earlier study."""
from pathlib import Path
import importlib.util
PATH=Path('__COT_PRIVATE_TEXT_00000__')
spec=importlib.util.spec_from_file_location('onehop_math',PATH)
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
