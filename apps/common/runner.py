"""Run a pipeline with a clean Ctrl-C.

THE PROBLEM
    `flow()` / `pipeline.wait()` blocks inside C++ and never returns to Python,
    so Python cannot deliver Ctrl-C (SIGINT) while it waits.

    NVIDIA's samples work around it with a child process + `terminate()`.
    But terminate() is SIGTERM = a hard kill: nvinferserver never unloads
    Triton, and the Python backends print "Non-graceful termination detected".

THE FIX (found while building the first pyservicemaker ladder)
    1. Build + run the pipeline in a child process.
    2. The child IGNORES SIGINT (Ctrl-C reaches the whole process group).
    3. The parent catches Ctrl-C and sets a multiprocessing.Event.
    4. A watcher thread in the child sees the event and calls pipeline.stop()
       (PLAYING -> NULL). Triton unloads cleanly, wait() returns, exit code 0.

USAGE
    def build(args):            # must RETURN the Flow (no trailing "()")
        return Flow(Pipeline("x")).capture([uri]).render()

    if __name__ == "__main__":
        run(build, args)
"""

import multiprocessing
import signal
import sys
import threading
import time


def _child(build, args, stop_event):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    flow_or_pipeline = build(args) if args is not None else build()
    # build() may return a Flow (has .pipeline) or a Pipeline
    pipeline = getattr(flow_or_pipeline, "pipeline", flow_or_pipeline)

    def watcher():
        stop_event.wait()
        print("\n[runner] stopping pipeline (PLAYING -> NULL) ...", flush=True)
        pipeline.stop()

    threading.Thread(target=watcher, daemon=True).start()
    t0 = time.time()
    pipeline.start().wait()          # returns on EOS, error, or stop()
    print(f"[runner] pipeline finished after {time.time() - t0:.1f}s", flush=True)


def run(build, args=None, on_start=None):
    """Run `build(args)` in a child process with graceful Ctrl-C handling.

    on_start: optional callable run in the PARENT after the child starts
              (lesson 09 uses it to read new prompts from the keyboard).
    """
    stop_event = multiprocessing.Event()
    proc = multiprocessing.Process(target=_child, args=(build, args, stop_event))
    proc.start()
    try:
        if on_start is not None:
            on_start(proc, stop_event)
        proc.join()
    except KeyboardInterrupt:
        stop_event.set()
        proc.join(timeout=15)        # give Triton time to unload
        if proc.is_alive():
            print("[runner] pipeline did not stop in time -> terminate()", flush=True)
            proc.terminate()
            proc.join()
    sys.exit(proc.exitcode or 0)
