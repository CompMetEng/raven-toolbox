"""Stand-ins for the worker of the sampler, used by the tests of the process handling (they must be importable
by a spawned process, so they live in a module of their own)."""
import os
import time


def dies(blob_path, seed_state, start_time, index, shared, queue, folders):
    if index == 1:
        os._exit(3)
    time.sleep(600)


def sleeps(blob_path, seed_state, start_time, index, shared, queue, folders):
    time.sleep(600)


def fails(blob_path, seed_state, start_time, index, shared, queue, folders):
    queue.put((index, None, "ValueError('boom')"))
    time.sleep(600)
