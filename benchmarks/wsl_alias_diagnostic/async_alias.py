"""Opt-in address translation for the single-GPU WSL Native KV experiment."""

import ctypes
import logging

import numpy as np

logger = logging.getLogger(__name__)


class PointerAttributes(ctypes.Structure):
    # CUDA 13 runtime ABI in the pinned benchmark image.
    _fields_ = [
        ("memory_type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("device_pointer", ctypes.c_void_p),
        ("host_pointer", ctypes.c_void_p),
        ("reserved", ctypes.c_long * 8),
    ]


def install():
    from vllm.v1.kv_offload.cpu import gpu_worker

    runtime = ctypes.CDLL("libcudart.so.13")
    get_attributes = runtime.cudaPointerGetAttributes
    get_attributes.argtypes = [ctypes.POINTER(PointerAttributes), ctypes.c_void_p]
    get_attributes.restype = ctypes.c_int

    pin_region = gpu_worker.pin_mmap_region
    init_handler = gpu_worker.SingleDirectionOffloadingHandler.__init__
    registered_range = None

    def device_alias(host_address):
        attributes = PointerAttributes()
        result = get_attributes(ctypes.byref(attributes), host_address)
        if (result or attributes.memory_type != 1
                or attributes.host_pointer != host_address
                or not attributes.device_pointer):
            raise RuntimeError(f"Expected a mapped CUDA host pointer, status={result}")
        return attributes.device_pointer

    def pin_full_region(region, worker_slot_only=False):
        nonlocal registered_range
        pin_region(region, worker_slot_only=worker_slot_only)
        start = region._base.data_ptr()
        if region.pinned_addresses != [start] or region._row_stride != region.cpu_page_size:
            raise RuntimeError("Expected one registration covering a single-rank KV region")
        end = start + region.total_size_bytes
        offset = device_alias(start) - start
        if device_alias(end - 1) - (end - 1) != offset:
            raise RuntimeError("CUDA aliases at registration boundaries have different offsets")
        registered_range = (start, end, offset)
        logger.warning("WSL KV alias experiment active (translated=%s)", bool(offset))

    def init(self, *args, **kwargs):
        init_handler(self, *args, **kwargs)
        if registered_range is None:
            return
        start, end, offset = registered_range
        swap_blocks = self._swap_blocks_batch
        gpu_to_cpu = self.gpu_to_cpu

        def swap_with_alias(src, dst, sizes, is_src_access_order_any=False):
            host_ptrs = (dst if gpu_to_cpu else src).numpy()
            lengths = sizes.numpy()
            if int(host_ptrs.min()) < start or int(host_ptrs.max()) + int(lengths.max()) > end:
                # With variable-size copies, confirm each range before rejecting.
                if np.any(host_ptrs < start) or np.any(host_ptrs + lengths > end):
                    raise RuntimeError("Native KV copy leaves the registered host range")
            # The worker retains these same pinned descriptors until its end
            # event completes and fills them again before pool reuse.
            host_ptrs += offset
            swap_blocks(src, dst, sizes, is_src_access_order_any=is_src_access_order_any)

        self._swap_blocks_batch = swap_with_alias

    gpu_worker.pin_mmap_region = pin_full_region
    gpu_worker.SingleDirectionOffloadingHandler.__init__ = init
