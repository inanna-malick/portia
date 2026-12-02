"""Run the real packaged fitter while observing its process, input frames, and HF loads."""
import json
import os
from pathlib import Path
import runpy
import sys

from mech_interp.circuit_gpu_fitter import worker


def record(**event):
    with open(os.environ["PORTIA_TEST_STAGE_CALLS"], "a", encoding="utf-8") as log:
        print(json.dumps({"pid": os.getpid(), **event}), file=log)


def record_frames(frames):
    for frame in frames:
        record(**json.loads(frame))
        yield frame


load_local_model = worker._load_local_model


def record_model_load(checkpoint, dtype, device):
    model = load_local_model(checkpoint, dtype, device)
    record(event="load", checkpoint=str(checkpoint))
    return model


if __name__ == "__main__":
    scripts = Path(worker.__file__).resolve().parents[2]
    record(event="start", scripts=str(scripts))
    worker._load_local_model = record_model_load
    sys.stdin = record_frames(sys.stdin)
    sys.argv = sys.argv[2:]  # Drop this script and "-m", retain module and its own args.
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
