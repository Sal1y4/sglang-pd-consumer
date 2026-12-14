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
    def register(self, ptr: int, length: int) -> None:
        pass  # nothing to pin: every copy goes through the engine's own slabs

    def deregister(self, ptr: int) -> None:
        pass

    def batch_register(self, ptrs: List[int], lengths: List[int]) -> None:
        pass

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

    def _transfer(self, session_id, buffers, dsts, lengths):
        stream = self._stream()
        sock = self._sock(session_id)
        pair = self._take_pair()
        try:
            pending = None  # (slab index) whose request is in flight
            for i, piece in enumerate(self._pieces(buffers, dsts, lengths)):
                slab = self._own[pair[i % 2]]
                # D2H into this slab; the other slab may still be read by the peer.
                for src, _, n, off in piece:
                    err = self.cudart.cudaMemcpyAsync(slab.ptr + off, src, n, _DEFAULT, stream.cuda_stream)
                    if err:
                        raise RuntimeError(f"cudaMemcpyAsync D2H failed ({err})")
                stream.synchronize()
                if pending is not None:
                    self._wait_ack(sock)
                sock.send(msgpack.packb([slab.path, slab.nbytes, [(off, dst, n) for _, dst, n, off in piece]]))
                pending = slab
            if pending is not None:
                self._wait_ack(sock)
        except Exception:
            # The REQ socket may be mid-exchange; drop it so the next call reconnects.
            self._tls.socks.pop(session_id, None).close()
            raise
        finally:
            self._give_pair(pair)

    @staticmethod
    def _wait_ack(sock, timeout_ms: int = 30000):
        if not sock.poll(timeout_ms):
            raise TimeoutError("no ack from receiver")
        ok = sock.recv()
        if ok != b"ok":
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
        self._ready.set()
        while True:
            msg = msgpack.unpackb(sock.recv())
            try:
                if msg[0] != "probe":
                    path, nbytes, items = msg
                    slab = self._peer_slabs.get(path)
                    if slab is None:
                        slab = self._peer_slabs[path] = _Slab(path, nbytes, create=False)
                    for off, dst, n in items:
                        err = self.cudart.cudaMemcpyAsync(dst, slab.ptr + off, n, _DEFAULT, stream.cuda_stream)
                        if err:
                            raise RuntimeError(f"cudaMemcpyAsync H2D failed ({err})")
                    stream.synchronize()
                sock.send(b"ok")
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
