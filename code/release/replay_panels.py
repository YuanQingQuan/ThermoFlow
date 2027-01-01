from pathlib import Path
import sys
import importlib
import json
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"code/v25"))
out=root/"outputs/replay"
out.mkdir(exist_ok=True)
for name in sys.argv[1:] or ["run_v25_figs2_to_5","run_v25_fig6_fig7c"]:
    mod=importlib.import_module(name)
    mod.OUT_DIR=out
    mod.main()
