"""Host-staged KV transfer engine for GPUs on one machine without P2P or RDMA.

Consumer multi-GPU boxes (RTX 4090 / 5090 class) have neither NVLink, PCIe
peer-to-peer, nor an RDMA NIC. There, Mooncake falls back to its TCP
transport and NIXL to UCX over TCP: each byte leaves the prefill GPU, goes
through the loopback network stack and is copied back up to the decode GPU.
Measured on an RTX 5070 box that path reaches ~0.9 GB/s (Mooncake TCP) and
~2.7 GB/s (UCX tcp+cuda_copy), while plain pinned-memory copies run at
~21 GB/s (D2H) / ~35 GB/s (H2D).

This engine keeps the PCIe hops and drops the network stack: the sender
copies its blocks into a shared, page-locked host slab (an anonymous memfd
the receiver opens through /proc/<pid>/fd, mapped and
``cudaHostRegister``-ed by both processes), and asks the receiver over
ZMQ to copy the slab into the destination addresses. Slabs are used in
pairs, so the sender's D2H of piece i+1 overlaps the receiver's H2D of
piece i. It implements ``KVTransferEngine``, so the Mooncake PD connector
uses it unchanged: select it with ``SGLANG_MOONCAKE_TRANSFER_ENGINE=hoststage``.

Scope: sender and receiver on the same host (the slab is a local file). The
receiver copies with ``cudaMemcpyDefault``, so destinations may be device
memory (KV) or host memory (aux / metadata buffers) alike.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import mmap
import os
import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple

import msgpack
import torch
import zmq

from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    KVTransferEngine,
    TransferIntent,
)
from sglang.srt.utils.network import NetworkAddress, get_free_port

logger = logging.getLogger(__name__)

_DEFAULT = 4  # cudaMemcpyDefault: direction inferred from the (UVA) pointers
# Debug: the receiver reads every destination back after the copy and the
# sender compares a CRC of it with the source bytes (slow; correctness only).
_VERIFY = os.environ.get("SGLANG_HOSTSTAGE_VERIFY", "0") == "1"


# Packing: under load the KV pool fragments and one request's KV becomes
# thousands of 2-4 KiB blocks; one cudaMemcpyAsync per block then costs more
# than the bytes. "auto" packs a piece when its mean block is below
# SGLANG_HOSTSTAGE_PACK_BELOW_KB: a GPU kernel gathers the blocks into a
# contiguous device buffer, one D2H copy fills the slab; the receiver does one
# H2D copy and a GPU scatter. Only for device memory on both ends.
_PACK = os.environ.get("SGLANG_HOSTSTAGE_PACK", "auto")
_PACK_BELOW = int(os.environ.get("SGLANG_HOSTSTAGE_PACK_BELOW_KB", "256")) << 10

_copy_kernel = None


def _get_copy_kernel():
    """Triton kernel: program i copies lens[i] 8-byte words from srcs[i] to dsts[i]."""
    global _copy_kernel
    if _copy_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _copy_blocks(srcs, dsts, nwords, BLOCK: tl.constexpr):
            i = tl.program_id(0)
            s = tl.load(srcs + i).to(tl.pointer_type(tl.int64))
            d = tl.load(dsts + i).to(tl.pointer_type(tl.int64))
            n = tl.load(nwords + i)
            for j in range(0, n, BLOCK):
                o = j + tl.arange(0, BLOCK)
                m = o < n
                tl.store(d + o, tl.load(s + o, mask=m), mask=m)

        _copy_kernel = _copy_blocks
    return _copy_kernel


def _launch_copy(srcs, dsts, lens, device, stream):
    """Batched device->device copy of 8-byte-aligned blocks (numpy int64 arrays)."""
    import numpy as np

    meta = torch.from_numpy(np.stack([srcs, dsts, lens // 8])).to(device, non_blocking=True)
    _get_copy_kernel()[(len(srcs),)](meta[0], meta[1], meta[2], BLOCK=512, num_warps=4)


class _Ranges:
    """Registered buffers and whether they are device memory, for fast
    vectorized "are all these blocks on the GPU?" checks."""

    class _Attr(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("device", ctypes.c_int),
                    ("devicePointer", ctypes.c_void_p), ("hostPointer", ctypes.c_void_p),
                    # newer CUDA appends reserved words: room so the call cannot write past us
                    ("_reserved", ctypes.c_char * 256)]

    def __init__(self, cudart):
        self.cudart = cudart
        self.items = []  # (start, end)
        self.starts = self.ends = None

    def add(self, ptr: int, length: int):
        import numpy as np

        a = self._Attr()
        if self.cudart.cudaPointerGetAttributes(ctypes.byref(a), ctypes.c_void_p(ptr)) != 0:
            return
        if a.type != 2:  # cudaMemoryTypeDevice
            return
        self.items = sorted(self.items + [(ptr, ptr + length)])
        self.starts = np.array([s for s, _ in self.items], dtype=np.int64)
        self.ends = np.array([e for _, e in self.items], dtype=np.int64)

    def all_device(self, ptrs, lens) -> bool:
        import numpy as np

        if self.starts is None:
            return False
        i = np.searchsorted(self.starts, ptrs, side="right") - 1
        return bool(((i >= 0) & (ptrs + lens <= self.ends[np.maximum(i, 0)])).all())


def _crc_regions(cudart, regions) -> int:
    """CRC32 over (ptr, n) regions, device or host, read with a blocking copy."""
    import zlib

    crc = 0
    for ptr, n in regions:
        buf = (ctypes.c_char * n)()
        err = cudart.cudaMemcpy(ctypes.c_void_p(ctypes.addressof(buf)), ctypes.c_void_p(ptr),
                                ctypes.c_size_t(n), ctypes.c_int(_DEFAULT))
        if err:
            raise RuntimeError(f"cudaMemcpy readback failed ({err})")
        crc = zlib.crc32(buf, crc)
    return crc


def _load_cudart():
    """libcudart matching torch's CUDA (torch ships it in nvidia/cu*/lib)."""
    import torch as _t

    names = []
    base = os.path.dirname(os.path.dirname(_t.__file__))
    for pat in ("nvidia/cu*/lib/libcudart.so*", "nvidia/cuda_runtime/lib/libcudart.so*"):
        names += sorted(glob.glob(os.path.join(base, pat)))
    names += ["libcudart.so", "libcudart.so.13", "libcudart.so.12"]
    for n in names:
        try:
            lib = ctypes.CDLL(n)
            lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.c_int, ctypes.c_void_p]
            lib.cudaMemcpyAsync.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    raise RuntimeError("hoststage transfer engine: libcudart not found")


def _memfd_create(name: str) -> int:
    """os.memfd_create, or the raw syscall where Python was built without it
    (python-build-standalone, as installed by uv, lacks it)."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), 0) if hasattr(libc, "memfd_create") else -1
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _default_dir(need: int) -> Optional[str]:
    """Named tmpfs files in /dev/shm when it has room: any process of the same
    user can open them. Else None = memfd, opened through /proc/<pid>/fd,
    which needs ptrace-level access to the peer (denied under Yama
    ptrace_scope >= 1 for processes that are not ancestors)."""
    try:
        st = os.statvfs("/dev/shm")
        if st.f_bavail * st.f_frsize >= 2 * need:
            return "/dev/shm"
    except OSError:
        pass
    return None


class _Slab:
    """One page-locked shared host buffer.

    Created as an anonymous memfd by default: the peer opens it through
    /proc/<pid>/fd/<fd>, so it lives in ordinary process memory and is not
    bounded by the (often 64 MiB) /dev/shm of a container. path=None asks for
    a memfd; a filesystem path makes a tmpfs file instead.
    """

    def __init__(self, path: Optional[str], nbytes: int, create: bool):
        self.nbytes = nbytes
        self._keep_fd = None
        if create and path is None:
            fd = _memfd_create("sglang-hoststage")
            self._keep_fd = fd  # the /proc path is valid only while this fd is open
            path = f"/proc/{os.getpid()}/fd/{fd}"
        else:
            fd = os.open(path, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0), 0o600)
        self.path = path
        try:
            if create:
                os.ftruncate(fd, nbytes)
            self.mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            if self._keep_fd is None:
                os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        err = torch.cuda.cudart().cudaHostRegister(self.ptr, nbytes, 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister({path}) failed: {err}")


class HostStagedTransferEngine(KVTransferEngine):
    def __init__(self, hostname: str, gpu_id: Optional[int] = None, ib_device: Optional[str] = None):
        self.hostname = hostname
        self.gpu_id = gpu_id if gpu_id is not None else 0
        self.ib_device = None
        self.slab_bytes = int(os.environ.get("SGLANG_HOSTSTAGE_SLAB_MB", "32")) << 20
        self.num_pairs = int(os.environ.get("SGLANG_HOSTSTAGE_SLAB_PAIRS", "4"))
        # /dev/shm files when it has room, else memfd (small container
        # /dev/shm). SGLANG_HOSTSTAGE_DIR forces a directory; "memfd" forces memfd.
        d = os.environ.get("SGLANG_HOSTSTAGE_DIR") or _default_dir(
            2 * self.num_pairs * self.slab_bytes
        )
        self.shm_dir = None if d == "memfd" else d
        self.cudart = _load_cudart()
        self.cudart.cudaPointerGetAttributes.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._ranges = _Ranges(self.cudart)
        self.ctx = zmq.Context.instance()

        # Receiver side: a ROUTER socket served by one copy thread.
        self.port = get_free_port()
        self.session_id = NetworkAddress(hostname, self.port).to_host_port_str()
        self._peer_slabs: Dict[str, _Slab] = {}
        self._ready = threading.Event()
        threading.Thread(target=self._serve, name="hoststage-recv", daemon=True).start()
        self._ready.wait()

        # Sender side: slab pairs handed out to concurrent batch_transfer_sync calls.
        self._tag = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._own: List[_Slab] = []
        import atexit  # __del__ does not run at interpreter exit: unlink /dev/shm files then

        atexit.register(self.__del__)
        self._free_pairs: List[Tuple[int, int]] = []
        self._pair_cv = threading.Condition()
        self._next_slab = 0
        self._tls = threading.local()
        self.stats = {"bytes": 0, "calls": 0, "seconds": 0.0}

    # ------------------------------------------------------------------ setup
    # Nothing to pin: every copy goes through the engine's own slabs. The
    # ranges only tell the packed path which blocks live in device memory.
    def register(self, ptr: int, length: int) -> None:
        self._ranges.add(ptr, length)

    def deregister(self, ptr: int) -> None:
        pass

    def batch_register(self, ptrs: List[int], lengths: List[int]) -> None:
        for p, n in zip(ptrs, lengths):
            self._ranges.add(p, n)

    def batch_deregister(self, ptrs: List[int]) -> int:
        return 0

    def _new_slab(self) -> int:
        path = (
            os.path.join(self.shm_dir, f"sglang-hoststage-{self._tag}-{self._next_slab}")
            if self.shm_dir
            else None
        )
        self._next_slab += 1
        self._own.append(_Slab(path, self.slab_bytes, create=True))
        return len(self._own) - 1

    def _take_pair(self) -> Tuple[int, int]:
        with self._pair_cv:
            while not self._free_pairs:
                if self._next_slab < 2 * self.num_pairs:
                    return self._new_slab(), self._new_slab()
                self._pair_cv.wait()
            return self._free_pairs.pop()

    def _give_pair(self, pair):
        with self._pair_cv:
            self._free_pairs.append(pair)
            self._pair_cv.notify()

    def _stream(self):
        s = getattr(self._tls, "stream", None)
        if s is None:
            torch.cuda.set_device(self.gpu_id)
            s = self._tls.stream = torch.cuda.Stream()
        return s

    def _sock(self, session_id: str):
        socks = getattr(self._tls, "socks", None)
        if socks is None:
            socks = self._tls.socks = {}
        s = socks.get(session_id)
        if s is None:
            s = self.ctx.socket(zmq.REQ)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(f"tcp://{session_id}")
            socks[session_id] = s
        return s

    # ------------------------------------------------------------------ send
    def batch_transfer_sync(self, session_id: str, buffers: List[int], peer_buffer_addresses: List[int],
                            lengths: List[int], intent: Optional[TransferIntent] = None) -> int:
        if not buffers:
            return 0
        t0 = time.perf_counter()
        try:
            self._transfer(session_id, buffers, peer_buffer_addresses, lengths)
        except Exception as e:  # the connector treats < 0 as a failed send
            logger.error("hoststage transfer to %s failed: %s", session_id, e)
            return -1
        self.stats["bytes"] += sum(lengths)
        self.stats["calls"] += 1
        self.stats["seconds"] += time.perf_counter() - t0
        return 0

    def _pieces(self, buffers, dsts, lengths):
        """Split the block list into slab-sized pieces (a block may straddle)."""
        piece, used = [], 0
        for src, dst, n in zip(buffers, dsts, lengths):
            off = 0
            while off < n:
                k = min(n - off, self.slab_bytes - used)
                piece.append((src + off, dst + off, k, used))
                used += k
                off += k
                if used == self.slab_bytes:
                    yield piece
                    piece, used = [], 0
        if piece:
            yield piece

    def _pack_arrays(self, buffers, dsts, lengths):
        """numpy (src, dst, len) when this call should take the packed path."""
        if _PACK == "0" or len(buffers) < 2:
            return None
        import numpy as np

        s = np.asarray(buffers, dtype=np.int64)
        d = np.asarray(dsts, dtype=np.int64)
        n = np.asarray(lengths, dtype=np.int64)
        if _PACK != "1" and n.mean() >= _PACK_BELOW:
            return None
        if n.max() > self.slab_bytes or ((s | d | n) & 7).any() or not self._ranges.all_device(s, n):
            return None
        return s, d, n

    def _packed_pieces(self, s, d, n):
        """Split at block boundaries into slab-sized pieces; yields arrays + slab offsets."""
        import numpy as np

        end = np.cumsum(n)
        start = 0
        while start < len(n):
            base = end[start] - n[start]
            stop = int(np.searchsorted(end, base + self.slab_bytes, side="right"))
            offs = end[start:stop] - n[start:stop] - base
            yield s[start:stop], d[start:stop], n[start:stop], offs, int(end[stop - 1] - base)
            start = stop

    def _staging(self):
        buf = getattr(self._tls, "staging", None)
        if buf is None:
            buf = self._tls.staging = torch.empty(self.slab_bytes, dtype=torch.uint8, device=f"cuda:{self.gpu_id}")
        return buf

    def _transfer(self, session_id, buffers, dsts, lengths):
        stream = self._stream()
        sock = self._sock(session_id)
        packed = self._pack_arrays(buffers, dsts, lengths)
        pair = self._take_pair()
        try:
            inflight, pending = False, None  # a request is out; its piece (for VERIFY)
            pieces =self._packed_pieces(*packed) if packed is not None else self._pieces(buffers, dsts, lengths)
            for i, piece in enumerate(pieces):
                slab = self._own[pair[i % 2]]
                # D2H into this slab; the other slab may still be read by the peer.
                if packed is not None:
                    s, d, n, offs, total = piece
                    staging = self._staging()
                    with torch.cuda.stream(stream):
                        _launch_copy(s, offs + staging.data_ptr(), n, staging.device, stream)
                    err = self.cudart.cudaMemcpyAsync(slab.ptr, staging.data_ptr(), total, _DEFAULT, stream.cuda_stream)
                    if err:
                        raise RuntimeError(f"cudaMemcpyAsync D2H failed ({err})")
                    msg = [slab.path, slab.nbytes, None, _VERIFY, d.tobytes(), offs.tobytes(), n.tobytes()]
                    piece = list(zip(s.tolist(), d.tolist(), n.tolist(), offs.tolist())) if _VERIFY else None
                    self.stats["packed"] = self.stats.get("packed", 0) + 1
                    if self.stats["packed"] in (1, 100, 1000, 10000):
                        logger.warning("hoststage: %d pieces sent packed", self.stats["packed"])
                else:
                    for src, _, n, off in piece:
                        err = self.cudart.cudaMemcpyAsync(slab.ptr + off, src, n, _DEFAULT, stream.cuda_stream)
                        if err:
                            raise RuntimeError(f"cudaMemcpyAsync D2H failed ({err})")
                    msg = [slab.path, slab.nbytes, [(off, dst, n) for _, dst, n, off in piece], _VERIFY]
                stream.synchronize()
                if inflight:
                    self._wait_ack(sock, pending if _VERIFY else None)
                sock.send(msgpack.packb(msg))
                inflight, pending = True, piece
            if inflight:
                self._wait_ack(sock, pending if _VERIFY else None)
        except Exception:
            # The REQ socket may be mid-exchange; drop it so the next call reconnects.
            self._tls.socks.pop(session_id, None).close()
            raise
        finally:
            self._give_pair(pair)

    def _wait_ack(self, sock, piece=None, timeout_ms: int = 30000):
        if not sock.poll(timeout_ms):
            raise TimeoutError("no ack from receiver")
        ok = sock.recv()
        if ok.startswith(b"ok:") and piece is not None:
            # SGLANG_HOSTSTAGE_VERIFY: the receiver read its destinations back
            # after the copy; compare with the source bytes read here.
            mine = _crc_regions(self.cudart, [(src, n) for src, _, n, _ in piece])
            self.stats["verified"] = self.stats.get("verified", 0) + 1
            if int(ok[3:]) != mine:
                self.stats["mismatch"] = self.stats.get("mismatch", 0) + 1
                logger.error("hoststage verify: MISMATCH piece of %d blocks, %d bytes (total %d/%d)",
                             len(piece), sum(p[2] for p in piece), self.stats["mismatch"], self.stats["verified"])
            elif self.stats["verified"] % 20 == 0:
                logger.warning("hoststage verify: %d pieces checked, %d mismatches",
                               self.stats["verified"], self.stats.get("mismatch", 0))
        elif not ok.startswith(b"ok"):
            raise RuntimeError(f"receiver error: {ok[:200]!r}")

    def send_probe(self, peer_session_id: str) -> int:
        s = self.ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        try:
            s.connect(f"tcp://{peer_session_id}")
            s.send(msgpack.packb(["probe"]))
            return 0 if s.poll(2000) and s.recv() == b"ok" else -1
        finally:
            s.close()

    # ------------------------------------------------------------------ receive
    def _serve(self):
        torch.cuda.set_device(self.gpu_id)
        stream = torch.cuda.Stream()
        sock = self.ctx.socket(zmq.REP)
        sock.bind(f"tcp://*:{self.port}")
        staging = None  # device buffer for packed pieces, allocated on first use
        self._ready.set()
        while True:
            msg = msgpack.unpackb(sock.recv())
            try:
                reply = b"ok"
                if msg[0] != "probe":
                    path, nbytes, items = msg[:3]
                    verify = len(msg) > 3 and msg[3]
                    slab = self._peer_slabs.get(path)
                    if slab is None:
                        slab = self._peer_slabs[path] = _Slab(path, nbytes, create=False)
                    scattered = False
                    if items is None:  # packed: one H2D, then a GPU scatter
                        import numpy as np

                        d, offs, n = (np.frombuffer(b, dtype=np.int64) for b in msg[4:7])
                        if self._ranges.all_device(d, n):
                            if staging is None or staging.numel() < nbytes:
                                staging = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{self.gpu_id}")
                            total = int(offs[-1] + n[-1])
                            err = self.cudart.cudaMemcpyAsync(staging.data_ptr(), slab.ptr, total, _DEFAULT,
                                                              stream.cuda_stream)
                            if err:
                                raise RuntimeError(f"cudaMemcpyAsync H2D failed ({err})")
                            with torch.cuda.stream(stream):
                                _launch_copy(offs + staging.data_ptr(), d, n, staging.device, stream)
                            scattered = True
                        # else destinations not known to be device memory: per block below
                        items = list(zip(offs.tolist(), d.tolist(), n.tolist())) if (verify or not scattered) else []
                    if not scattered:
                        for off, dst, n in items:
                            err = self.cudart.cudaMemcpyAsync(dst, slab.ptr + off, n, _DEFAULT, stream.cuda_stream)
                            if err:
                                raise RuntimeError(f"cudaMemcpyAsync H2D failed ({err})")
                    stream.synchronize()
                    if verify:
                        reply = b"ok:%d" % _crc_regions(self.cudart, [(dst, n) for _, dst, n in items])
                sock.send(reply)
            except Exception as e:
                logger.error("hoststage receive failed: %s", e)
                sock.send(repr(e).encode())

    def __del__(self):
        for s in getattr(self, "_own", []):
            if s.path.startswith("/proc/"):
                continue  # memfd: freed with the last mapping
            try:
                os.unlink(s.path)
            except OSError:
                pass
