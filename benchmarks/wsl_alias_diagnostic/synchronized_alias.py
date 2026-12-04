"""Capture Native KV descriptors and check one block per transfer."""
import ctypes
import json
import os
import threading
import time
import traceback

try:
    import numpy as np
    import torch
    from vllm import _custom_ops as ops

    class Attr(ctypes.Structure):
        _fields_ = [('type', ctypes.c_int), ('device', ctypes.c_int),
                    ('devicePointer', ctypes.c_void_p), ('hostPointer', ctypes.c_void_p),
                    ('reserved', ctypes.c_long * 8)]

    rt = ctypes.CDLL('libcudart.so.13')
    original = ops.swap_blocks_batch
    counter = 0
    lock = threading.Lock()

    def pointer_attr(address):
        attr = Attr()
        rc = rt.cudaPointerGetAttributes(ctypes.byref(attr), ctypes.c_void_p(address))
        if rc:
            raise RuntimeError(f'cudaPointerGetAttributes failed: {rc}')
        return attr

    def instrumented(src, dst, sizes, is_src_access_order_any=False):
        global counter
        with lock:
            counter += 1
            num = counter
        path = f'/debug/call-{os.getpid()}-{num:04d}'
        metadata = {'number': num, 'unix_time': time.time(), 'count': src.numel(),
                    'any_order': is_src_access_order_any}
        np.savez(path + '.npz', src=src.numpy(), dst=dst.numpy(), sizes=sizes.numpy())
        try:
            torch.cuda.synchronize()
            transformed = []
            for label, ptrs in [('src', src), ('dst', dst)]:
                first, last = int(ptrs[0]), int(ptrs[-1])
                a, b = pointer_attr(first), pointer_attr(last)
                metadata[label + '_types'] = [a.type, b.type]
                if a.type != b.type:
                    raise RuntimeError(f'{label} endpoint types differ')
                if a.type == 1:
                    delta = a.devicePointer - first
                    if b.devicePointer - last != delta:
                        raise RuntimeError(f'{label} endpoint alias offsets differ')
                    alias = torch.empty_like(ptrs, pin_memory=True)
                    alias.copy_(ptrs + delta)
                    transformed.append(alias)
                    metadata[label + '_translated'] = True
                else:
                    transformed.append(ptrs)
                    metadata[label + '_translated'] = False
            # Check the first page of each transfer against an independently
            # copied snapshot; this is not an exhaustive cache validation.
            n = int(sizes[0])
            scratch = torch.empty(n, dtype=torch.uint8, pin_memory=True)
            dst_desc = torch.tensor([scratch.data_ptr()], dtype=torch.int64, pin_memory=True)
            if metadata['src_translated']:
                before = ctypes.string_at(int(src[0]), n)
            else:
                original(transformed[0][:1], dst_desc, sizes[:1], is_src_access_order_any=False)
                torch.cuda.current_stream().synchronize()
                before = scratch.numpy().tobytes()
            original(transformed[0], transformed[1], sizes,
                     is_src_access_order_any=is_src_access_order_any)
            torch.cuda.current_stream().synchronize()
            if metadata['dst_translated']:
                after = ctypes.string_at(int(dst[0]), n)
            else:
                original(dst[:1], dst_desc, sizes[:1], is_src_access_order_any=False)
                torch.cuda.current_stream().synchronize()
                after = scratch.numpy().tobytes()
            metadata['first_page_equal'] = before == after
            if before != after:
                raise RuntimeError('first page did not match')
            with open(path + '.status', 'w') as f:
                f.write('synchronized; first page matched\n')
        except Exception:
            with open(path + '.status', 'w') as f:
                f.write(traceback.format_exc())
            raise
        finally:
            with open(path + '.json', 'w') as f:
                json.dump(metadata, f, indent=2)

    ops.swap_blocks_batch = instrumented
    with open(f'/debug/install-{os.getpid()}.txt', 'w') as f:
        f.write('alias diagnostic installed\n')
except Exception:
    with open(f'/debug/install-{os.getpid()}.txt', 'w') as f:
        f.write(traceback.format_exc())
