"""Check a small CUDA copy through Native's batch operator in a fresh process.

Run one case per process: an illegal CUDA address poisons the CUDA context.
This is a correctness diagnostic, not a throughput benchmark. mmap-backed
memory uses the same CUDA runtime registration helper as Native KV offload.
"""

import argparse
import ctypes
import json
import mmap
import os
import tempfile
import uuid

import torch
from vllm import _custom_ops as ops
from vllm.v1.kv_offload.cpu.host_register import host_register, host_unregister
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.gpu_worker import pin_mmap_region


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', choices=('registered', 'segmented', 'pinned', 'pageable'), required=True)
    p.add_argument('--direction', choices=('d2h', 'h2d'), required=True)
    p.add_argument('--method', choices=('batch', 'torch'), required=True)
    p.add_argument('--size-mib', type=int, default=16)
    p.add_argument('--region-mib', type=int,
                   help='Register this mmap size while copying only size-mib')
    p.add_argument('--block-kib', type=int, default=64)
    p.add_argument('--layers', type=int, default=1,
                   help='Interleave this many layer pages per host KV block')
    p.add_argument('--device-layer-stride', type=int,
                   help='Device byte stride between layers; defaults to packed pages')
    p.add_argument('--segments', type=int, default=32)
    p.add_argument('--use-device-alias', action='store_true',
                   help='Pass CUDA-reported device alias for registered host addresses')
    args = p.parse_args()
    size = args.size_mib * 1024 * 1024
    region_size = (args.region_mib or args.size_mib) * 1024 * 1024
    block = args.block_kib * 1024
    if size <= 0 or region_size < size or block <= 0 or args.layers <= 0 or size % (block * args.layers):
        raise ValueError('size must be a positive multiple of block size')
    layer_bytes = size // args.layers
    device_stride = args.device_layer_stride or layer_bytes
    if device_stride < layer_bytes:
        raise ValueError('device-layer-stride cannot overlap layers')
    if args.method == 'torch' and device_stride != layer_bytes:
        raise ValueError('torch copy requires packed device layers')
    torch.cuda.set_device(0)
    mm = fd = region = None
    registered = False
    if args.host == 'segmented':
        row_size = args.layers * block
        chunks = region_size // row_size
        if chunks * row_size < size:
            raise ValueError('region too small after rounding to whole KV rows')
        region = SharedOffloadRegion(engine_id='probe-' + uuid.uuid4().hex,
                                    num_chunks=chunks, rank=0,
                                    kv_bytes_per_chunk=row_size, cpu_page_size=row_size,
                                    num_segments=args.segments, barrier=lambda: None)
        host = region.base_tensor[:size].view(torch.uint8)
        pin_mmap_region(region, worker_slot_only=True)
        registered = region.is_pinned
        if not registered:
            raise RuntimeError('Native mmap region registration failed')
    elif args.host == 'registered':
        fd, path = tempfile.mkstemp(prefix='kv-reg-probe-', dir='/dev/shm')
        os.unlink(path)
        os.ftruncate(fd, region_size)
        mm = mmap.mmap(fd, region_size, flags=mmap.MAP_SHARED,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE)
        host = torch.frombuffer(mm, dtype=torch.uint8, count=size)
        host.fill_(0)
        registered = host_register(host.data_ptr(), region_size)
        if not registered:
            raise RuntimeError('cudaHostRegister failed')
    else:
        host = torch.empty(size, dtype=torch.uint8, pin_memory=args.host == 'pinned')
    device = torch.empty((args.layers - 1) * device_stride + layer_bytes,
                         dtype=torch.uint8, device='cuda')
    class PointerAttributes(ctypes.Structure):
        _fields_ = [('type', ctypes.c_int), ('device', ctypes.c_int),
                    ('device_pointer', ctypes.c_void_p), ('host_pointer', ctypes.c_void_p),
                    ('reserved', ctypes.c_long * 8)]
    cudart = ctypes.CDLL('libcudart.so.13')
    attributes = PointerAttributes()
    attr_status = cudart.cudaPointerGetAttributes(ctypes.byref(attributes),
                                                   ctypes.c_void_p(host.data_ptr()))
    alias_offset = ((attributes.device_pointer or 0) - host.data_ptr()) if attr_status == 0 else None
    if args.use_device_alias and (attr_status != 0 or not attributes.device_pointer):
        raise RuntimeError('No CUDA device alias for host buffer')
    print(json.dumps({'event': 'allocated', 'host': args.host, 'direction': args.direction,
                      'method': args.method, 'size': size, 'region_size': region_size,
                      'block': block, 'layers': args.layers, 'device_stride': device_stride,
                      'actual_segments': len(region._segments) if region else None,
                      'actual_region_size': region.total_size_bytes if region else region_size,
                      'pointer_query_status': attr_status, 'pointer_type': attributes.type,
                      'host_device_alias_differs': bool(alias_offset),
                      'use_device_alias': args.use_device_alias,
                      'host_is_pinned': host.is_pinned(), 'registered': registered,
                      'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                      'cuda': torch.version.cuda}), flush=True)
    try:
        if args.direction == 'd2h':
            host.fill_(0)
            for layer in range(args.layers):
                device[layer * device_stride:layer * device_stride + layer_bytes].fill_((layer % 251) + 1)
        else:
            host_view = host.view(-1, args.layers, block)
            for layer in range(args.layers):
                host_view[:, layer, :].fill_((layer % 251) + 1)
            device.zero_()
        torch.cuda.synchronize()
        if args.method == 'torch':
            if args.direction == 'd2h':
                host.copy_(device, non_blocking=True)
            else:
                device.copy_(host, non_blocking=True)
        else:
            count = size // block
            host_base = attributes.device_pointer if args.use_device_alias else host.data_ptr()
            device_base = device.data_ptr()
            src_base, dst_base = ((device_base, host_base) if args.direction == 'd2h'
                                  else (host_base, device_base))
            # Native uses pinned descriptors when PIN_MEMORY is enabled.
            desc_pin = args.host != 'pageable'
            pages_per_layer = count // args.layers
            layer_ids = torch.arange(args.layers, dtype=torch.int64).repeat_interleave(pages_per_layer)
            block_ids = torch.arange(pages_per_layer, dtype=torch.int64).repeat(args.layers)
            device_offsets = layer_ids * device_stride + block_ids * block
            host_offsets = (block_ids * args.layers + layer_ids) * block
            src_offsets, dst_offsets = ((device_offsets, host_offsets) if args.direction == 'd2h'
                                        else (host_offsets, device_offsets))
            src = torch.empty(count, dtype=torch.int64, pin_memory=desc_pin)
            dst = torch.empty(count, dtype=torch.int64, pin_memory=desc_pin)
            sizes = torch.empty(count, dtype=torch.int64, pin_memory=desc_pin)
            src.copy_(src_offsets + src_base)
            dst.copy_(dst_offsets + dst_base)
            sizes.fill_(block)
            ops.swap_blocks_batch(src, dst, sizes,
                                  is_src_access_order_any=args.direction == 'h2d')
        print(json.dumps({'event': 'submitted'}), flush=True)
        torch.cuda.synchronize()
        if args.method == 'torch' and args.layers > 1:
            # A single contiguous copy does not transpose interleaved layers.
            expected = (device.cpu() if args.direction == 'd2h' else host)
            actual = host if args.direction == 'd2h' else device.cpu()
            correct = bool(torch.equal(actual, expected))
        elif args.direction == 'd2h':
            actual = host.view(-1, args.layers, block)
            expected = ((torch.arange(args.layers, dtype=torch.int16) % 251) + 1).to(torch.uint8)
            correct = bool(torch.all(actual == expected.view(1, -1, 1)).item())
        else:
            correct = all(bool(torch.all(device[layer * device_stride:layer * device_stride + layer_bytes]
                                         == (layer % 251) + 1).item()) for layer in range(args.layers))
        print(json.dumps({'event': 'complete', 'correct': correct}), flush=True)
        if not correct:
            raise RuntimeError('copied bytes differ')
    finally:
        if registered and region is None:
            host_unregister(host.data_ptr())
        actual = expected = host_view = None
        del host
        if region is not None:
            region.cleanup()
        if mm is not None:
            mm.close()
        if fd is not None:
            os.close(fd)


if __name__ == '__main__':
    main()
