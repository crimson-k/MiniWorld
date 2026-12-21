"""Prepare one encoded microbatch ahead on a dedicated frozen-VAE GPU."""

from queue import Full, Queue
from threading import Event, Thread

import torch


def prefetch_latents(batches, encode, *, encoder_device, model_device):
    encoder_stream = torch.cuda.Stream(device=encoder_device)
    encoder_stream.wait_stream(torch.cuda.current_stream(device=encoder_device))
    source_copy = torch.cuda.Stream(device=encoder_device)
    model_copy = torch.cuda.Stream(device=model_device)
    training_stream = torch.cuda.current_stream(device=model_device)

    ready = Queue(maxsize=2)
    stop = Event()

    def offer(item):
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def produce():
        try:
            with torch.cuda.device(encoder_device), torch.cuda.stream(encoder_stream):
                for step, batch in batches:
                    if stop.is_set():
                        break
                    latents, condition, _ = encode(batch)
                    done = encoder_stream.record_event()
                    if not offer((step, latents, condition, done, batch.get("joint_targets"))):
                        break
        except BaseException as error:
            offer(error)
        finally:
            offer(None)

    worker = Thread(target=produce, name="miniworld-vae-prefetch")
    worker.start()
    try:
        while True:
            item = ready.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            step, latents, condition, done, joint_targets = item
            with torch.cuda.stream(source_copy), torch.cuda.stream(model_copy):
                source_copy.wait_event(done)
                model_latents = latents.to(model_device, non_blocking=True)
                parts = condition if isinstance(condition, tuple) else (condition,)
                moved = tuple(x.to(model_device, non_blocking=True) for x in parts)
                model_condition = moved if isinstance(condition, tuple) else moved[0]
                latents.record_stream(source_copy)
                for x in parts:
                    x.record_stream(source_copy)
                copied = model_copy.record_event()
            training_stream.wait_event(copied)
            model_latents.record_stream(training_stream)
            for x in moved:
                x.record_stream(training_stream)
            yield step, (model_latents, model_condition, None, joint_targets)
    finally:
        stop.set()
        worker.join()
        encoder_stream.synchronize()
