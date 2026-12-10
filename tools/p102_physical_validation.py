#!/usr/bin/env python3
"""Opt-in physical P102-100 validation; never changes driver or PCI config."""
import argparse
import ctypes as C
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SYS = Path("/sys/bus/pci/devices")
RS = Path("/sys/module/nvidia_rs")
SELF = Path(__file__).resolve()
I, U, P, Z, D = C.c_int, C.c_uint, C.c_void_p, C.c_size_t, C.c_uint64
MIB = 1024 * 1024
PTX = b"""
.version 6.0
.target sm_61
.address_size 64
.visible .entry fill(.param .u64 dst) {
 .reg .b32 %r<3>; .reg .b64 %a<4>;
 ld.param.u64 %a1,[dst]; mov.u32 %r1,%tid.x;
 xor.b32 %r2,%r1,0x13579bdf;
 mul.wide.u32 %a2,%r1,4; add.u64 %a3,%a1,%a2;
 st.global.u32 [%a3],%r2; ret;
}
.visible .entry copy_peer(.param .u64 dst,.param .u64 src) {
 .reg .b32 %r<3>; .reg .b64 %a<6>;
 ld.param.u64 %a1,[dst]; ld.param.u64 %a2,[src];
 mov.u32 %r1,%tid.x; mul.wide.u32 %a3,%r1,4;
 add.u64 %a4,%a1,%a3; add.u64 %a5,%a2,%a3;
 ld.global.u32 %r2,[%a5]; st.global.u32 [%a4],%r2; ret;
}
"""

def emit(kind, **fields):
    print(json.dumps({"event": kind, **fields}, sort_keys=True), flush=True)

def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None

def bdf(s):
    m = re.fullmatch(r"([0-9a-fA-F]{1,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", s)
    if not m:
        raise ValueError("invalid PCI BDF: " + s)
    return f"{int(m[1],16):04x}:{m[2].lower()}:{m[3].lower()}.{m[4]}"

def linked(p):
    return p.resolve().name if p.exists() else None

def health():
    taint = int((Path("/proc/sys/kernel/tainted")).read_text())
    if taint & (128 | 32):
        raise RuntimeError(f"kernel oops/bad-page taint: {taint}")
    ps = subprocess.run(["ps", "-eLo", "pid=,stat=,comm="], text=True,
                        capture_output=True, timeout=5, check=True)
    for line in ps.stdout.splitlines():
        p = line.split(None, 2)
        if len(p) == 3 and p[1].startswith("D") and re.search(
            r"nv_open_q|nvidia|nv_queue|rmmod|insmod", p[2]
        ) and not p[2].startswith("nvidia_rs_rt"):
            raise RuntimeError("stuck GPU task: " + line)
    return taint

def links(bs):
    return {s: {k: read(SYS / s / k) for k in (
        "current_link_speed", "current_link_width", "max_link_speed",
        "max_link_width")} for s in bs}

def snapshot(bs):
    result = {}
    for s in bs:
        p = SYS / s
        if read(p / "vendor") != "0x10de" or read(p / "device") != "0x1b07":
            raise RuntimeError("not a physical P102-100 (10de:1b07): " + s)
        parent = p.resolve().parent
        ports = [s]
        if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", parent.name):
            ports.append(parent.name)
        pci = {}
        for port in ports:
            cmd = subprocess.run(["lspci", "-D", "-vv", "-s", port], text=True,
                                 capture_output=True, timeout=5)
            if "LnkCap:" not in cmd.stdout:
                try:
                    privileged = subprocess.run(["sudo", "-n", "lspci", "-D", "-vv", "-s", port],
                                                text=True, capture_output=True, timeout=5)
                    if privileged.returncode == 0:
                        cmd = privileged
                except (OSError, subprocess.TimeoutExpired):
                    pass
            pci[port] = {"rc": cmd.returncode, "stderr": cmd.stderr,
                         "lines": [x.strip() for x in cmd.stdout.splitlines()
                                   if re.search(r"LnkCap|LnkSta|LnkCtl2|Kernel driver", x)]}
        result[s] = {"driver": linked(p / "driver"),
                     "module": linked(p / "driver/module"),
                     "links": links([s])[s], "pci": pci}
    return result

def kernel_log():
    for cmd in (["dmesg"], ["sudo", "-n", "dmesg"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                return [l for l in r.stdout.splitlines()
                        if re.search(r"4c470250|4c470251|4c47_025[01]|NVRM|Xid|AER:|nvidia_rs|BUG:|Oops:|WARNING:", l, re.I)]
        except (OSError, subprocess.TimeoutExpired):
            pass
    raise RuntimeError("dmesg unavailable; use sudo -v before the run")

def check_driver(bs, mode):
    snap = snapshot(bs)
    if mode == "stock":
        if RS.exists() or any(v["module"] != "nvidia" for v in snap.values()):
            raise RuntimeError("stock driver required on every selected GPU")
    elif not RS.exists() or Path("/sys/bus/pci/drivers/nvidia").exists() or any(
        v["module"] != "nvidia_rs" and v["driver"] != "nvidia_rs" for v in snap.values()
    ):
        raise RuntimeError("nvidia_rs only required on every selected GPU")
    return snap

class CUDA:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        self.bind("cuInit", U)(0)

    def bind(self, name, *types):
        f = getattr(self.lib, name)
        f.argtypes, f.restype = list(types), I
        def call(*args):
            rc = f(*args)
            if rc:
                raise RuntimeError(f"{name}: CUresult={rc}")
        return call

    def devices(self, bs):
        n = I()
        self.bind("cuDeviceGetCount", C.POINTER(I))(C.byref(n))
        found = {}
        for i in range(n.value):
            buf = C.create_string_buffer(32)
            self.bind("cuDeviceGetPCIBusId", P, I, I)(buf, len(buf), i)
            found[bdf(buf.value.decode())] = i
        emit("cuda_devices", devices=found)
        if not set(bs) <= found.keys():
            raise RuntimeError("CUDA did not enumerate all selected PCI devices")
        return [found[s] for s in bs]

    def context(self, dev):
        ctx = P()
        self.bind("cuDevicePrimaryCtxRetain", C.POINTER(P), I)(C.byref(ctx), dev)
        self.current(ctx)
        return ctx

    def current(self, ctx):
        self.bind("cuCtxSetCurrent", P)(ctx)

    def release(self, dev):
        self.current(None)
        self.bind("cuDevicePrimaryCtxRelease_v2", I)(dev)

    def alloc(self, size):
        d = D()
        self.bind("cuMemAlloc_v2", C.POINTER(D), Z)(C.byref(d), size)
        return d

    def free(self, d):
        self.bind("cuMemFree_v2", D)(d)

    def dtoh(self, h, d, n):
        self.bind("cuMemcpyDtoH_v2", P, D, Z)(h, d, n)

    def sync(self):
        self.bind("cuCtxSynchronize")()

    def module(self, name):
        mod, fn = P(), P()
        self.bind("cuModuleLoadData", C.POINTER(P), C.c_char_p)(C.byref(mod), PTX)
        self.bind("cuModuleGetFunction", C.POINTER(P), P, C.c_char_p)(C.byref(fn), mod, name)
        return mod, fn

    def launch(self, fn, *ptrs):
        args = (P * len(ptrs))(*(C.cast(C.byref(x), P) for x in ptrs))
        self.bind("cuLaunchKernel", P, U, U, U, U, U, U, U, P, P, P)(
            fn, 1, 1, 1, 256, 1, 1, 0, None, args, None)
        self.sync()

    def unload(self, mod):
        self.bind("cuModuleUnload", P)(mod)

def smi(bs):
    for args in (["--query-gpu=pci.bus_id,name,driver_version,memory.total,memory.used,pcie.link.gen.current,pcie.link.width.current",
                  "--format=csv,noheader,nounits"],
                 ["--query-compute-apps=pid", "--format=csv,noheader,nounits"]):
        health()
        r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True)
        emit("nvml", args=args, rc=r.returncode, stdout=r.stdout, stderr=r.stderr)
        if r.returncode:
            raise RuntimeError("nvidia-smi failed")
        if args[0].startswith("--query-gpu"):
            found = {}
            for row in csv.reader(r.stdout.splitlines()):
                if len(row) != 7:
                    raise RuntimeError("unexpected NVML GPU query output")
                found[bdf(row[0].strip())] = row
            for s in bs:
                if s not in found:
                    raise RuntimeError("NVML did not enumerate " + s)
                total = int(found[s][3].strip())
                if not 9*1024 <= total <= 10*1024:
                    raise RuntimeError(f"unexpected NVML VRAM size on {s}: {total} MiB")
        if args[0].startswith("--query-compute") and r.stdout.strip() not in ("", "No running processes found"):
            raise RuntimeError("compute clients present; stop workloads manually")

def single(bs, expect_gen):
    cuda = CUDA()
    dev = cuda.devices(bs)[0]
    major, minor = I(), I()
    for attr, dest in ((75, major), (76, minor)):
        cuda.bind("cuDeviceGetAttribute", C.POINTER(I), I, I)(C.byref(dest), attr, dev)
    if (major.value, minor.value) != (6, 1):
        raise RuntimeError("expected SM 6.1")
    ctx = cuda.context(dev)
    free, total = Z(), Z()
    cuda.bind("cuMemGetInfo_v2", C.POINTER(Z), C.POINTER(Z))(C.byref(free), C.byref(total))
    emit("context", bdf=bs[0], free_bytes=free.value, total_bytes=total.value,
         compute_capability="6.1", links=links(bs))
    if not 9 * 1024**3 <= total.value <= 10 * 1024**3:
        raise RuntimeError("unexpected P102 CUDA VRAM total")
    d = cuda.alloc(16 * MIB)
    mod, fn = cuda.module(b"fill")
    cuda.launch(fn, d)
    buf = (U * 256)()
    cuda.dtoh(buf, d, C.sizeof(buf))
    if list(buf) != [i ^ 0x13579bdf for i in range(256)]:
        raise RuntimeError("SM61 PTX kernel returned wrong data")
    emit("kernel", status="PASS", sha256=hashlib.sha256(bytes(buf)).hexdigest())
    cuda.unload(mod)
    size, reps = 16 * MIB, 16
    h = P()
    cuda.bind("cuMemAllocHost_v2", C.POINTER(P), Z)(C.byref(h), size)
    C.memset(h, 0x5a, size)
    upload = cuda.bind("cuMemcpyHtoD_v2", D, P, Z)
    download = cuda.bind("cuMemcpyDtoH_v2", P, D, Z)
    samples = []
    for direction, fn in (("H2D", lambda: upload(d, h, size)),
                          ("D2H", lambda: download(h, d, size))):
        fn()
        if direction == "D2H":
            C.memset(h, 0, size)
        elapsed = 0.0
        for i in range(reps):
            start = time.monotonic()
            fn()
            elapsed += time.monotonic() - start
            if i in (0, reps//2, reps-1):
                samples.append(links(bs))
        emit("pinned_copy", direction=direction, bytes=size, repeats=reps,
             GBps=size * reps / elapsed / 1e9, link_samples=samples[-3:])
    if C.string_at(h, size) != b"\x5a" * size:
        raise RuntimeError("pinned copy data mismatch")
    emit("active_pci", snapshot=snapshot(bs))
    cuda.bind("cuMemFreeHost", P)(h)
    cuda.free(d)
    cuda.release(dev)
    if expect_gen:
        target = {1: "2.5", 2: "5", 3: "8"}[expect_gen]
        speeds = [v[bs[0]]["current_link_speed"] for v in samples]
        if not any(s and s.split()[0].rstrip("0").rstrip(".") == target for s in speeds):
            raise RuntimeError(f"Gen{expect_gen} not observed in copy samples: {speeds}")

def peers(bs, require):
    cuda = CUDA()
    ids = cuda.devices(bs)
    ctxs = [cuda.context(i) for i in ids]
    missing = []
    for i, dst in enumerate(ids):
        for j, src in enumerate(ids):
            if i == j:
                continue
            can = I()
            cuda.bind("cuDeviceCanAccessPeer", C.POINTER(I), I, I)(C.byref(can), dst, src)
            emit("peer_capability", src=bs[j], dst=bs[i], supported=bool(can.value))
            if not can.value:
                missing.append((bs[j], bs[i]))
                continue
            cuda.current(ctxs[j])
            source = cuda.alloc(MIB)
            cuda.bind("cuMemsetD32_v2", D, U, Z)(source, 0x1234abcd, MIB//4)
            cuda.sync()
            cuda.current(ctxs[i])
            cuda.bind("cuCtxEnablePeerAccess", P, U)(ctxs[j], 0)
            dest = cuda.alloc(MIB)
            mod, fn = cuda.module(b"copy_peer")
            cuda.launch(fn, dest, source)
            check = (U * 256)()
            cuda.dtoh(check, dest, C.sizeof(check))
            if any(v != 0x1234abcd for v in check):
                raise RuntimeError("direct peer kernel data mismatch")
            start = time.monotonic()
            for _ in range(16):
                cuda.bind("cuMemcpyPeer", D, P, D, P, Z)(dest, ctxs[i], source, ctxs[j], MIB)
            cuda.sync()
            elapsed = time.monotonic() - start
            host = (U * (MIB//4))()
            cuda.dtoh(host, dest, MIB)
            if any(v != 0x1234abcd for v in host):
                raise RuntimeError("peer copy data mismatch")
            emit("peer_transfer", src=bs[j], dst=bs[i], status="PASS",
                 GBps=16*MIB/elapsed/1e9, bytes=MIB, repeats=16)
            cuda.unload(mod)
            cuda.free(dest)
            cuda.bind("cuCtxDisablePeerAccess", P)(ctxs[j])
            cuda.current(ctxs[j])
            cuda.free(source)
    for dev in ids:
        cuda.release(dev)
    emit("peer_summary", unavailable=missing)
    if require and missing:
        raise RuntimeError("required P2P pairs unavailable")

def nccl(bs):
    try:
        lib = C.CDLL("libnccl.so.2")
    except OSError as exc:
        emit("nccl", status="BLOCKED", reason=str(exc))
        return 77
    def call(name, types, *args):
        f = getattr(lib, name)
        f.argtypes, f.restype = types, I
        rc = f(*args)
        if rc:
            raise RuntimeError(f"{name}: ncclResult={rc}")
    cuda = CUDA()
    ids = cuda.devices(bs)
    ctxs = [cuda.context(i) for i in ids]
    n = len(ids)
    comm = (P * n)()
    ranks = (I * n)(*ids)
    ver = I()
    call("ncclGetVersion", [C.POINTER(I)], C.byref(ver))
    emit("nccl_version", version=ver.value, p2p_disable=os.getenv("NCCL_P2P_DISABLE"))
    call("ncclCommInitAll", [C.POINTER(P), I, C.POINTER(I)], comm, n, ranks)
    for count in (1024, 1024*1024):
        ds, streams = [], []
        for i, ctx in enumerate(ctxs):
            cuda.current(ctx)
            d = cuda.alloc(count*4)
            cuda.bind("cuMemsetD32_v2", D, U, Z)(d, i+1, count)
            cuda.sync()
            st = P()
            cuda.bind("cuStreamCreate", C.POINTER(P), U)(C.byref(st), 0)
            ds.append(d)
            streams.append(st)
        start = time.monotonic()
        call("ncclGroupStart", [])
        for i, ctx in enumerate(ctxs):
            cuda.current(ctx)
            call("ncclAllReduce", [P, P, Z, I, I, P, P],
                 P(ds[i].value), P(ds[i].value), count, 2, 0, comm[i], streams[i])
        call("ncclGroupEnd", [])
        for i, ctx in enumerate(ctxs):
            cuda.current(ctx)
            cuda.bind("cuStreamSynchronize", P)(streams[i])
        elapsed = time.monotonic() - start
        want = n*(n+1)//2
        for i, ctx in enumerate(ctxs):
            cuda.current(ctx)
            host = (I * count)()
            cuda.dtoh(host, ds[i], count*4)
            if any(x != want for x in host):
                raise RuntimeError(f"NCCL incorrect rank {i}")
            cuda.bind("cuStreamDestroy_v2", P)(streams[i])
            cuda.free(ds[i])
        emit("nccl_allreduce", status="PASS", ranks=n, count=count,
             seconds=elapsed, expected=want)
    for i, ctx in enumerate(ctxs):
        cuda.current(ctx)
        call("ncclCommDestroy", [P], comm[i])
    for dev in ids:
        cuda.release(dev)
    return 0

def worker(a):
    if a.worker == "nvml":
        smi(a.bdf)
    elif a.worker == "single":
        single(a.bdf, a.expect_gen)
    elif a.worker == "peer":
        peers(a.bdf, a.require_p2p)
    elif a.worker == "nccl":
        return nccl(a.bdf)
    return 0

def run_child(a, out, name, extra_env=None):
    health()
    check_driver(a.bdf, a.driver)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    env.update(extra_env or {})
    cmd = [sys.executable, str(SELF), "--worker", name, "--driver", a.driver, "--ack-risk"]
    for s in a.bdf:
        cmd += ["--bdf", s]
    if a.expect_gen:
        cmd += ["--expect-gen", str(a.expect_gen)]
    if a.require_p2p:
        cmd += ["--require-p2p"]
    log = out / (name + ("-host" if env.get("NCCL_P2P_DISABLE") == "1" and name == "nccl"
                          else "-native" if name == "nccl" else "") + ".log")
    with log.open("w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True, pass_fds=(a.lockfd,))
        try:
            rc = p.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            # Do not signal a potentially wedged CUDA client: recovery is unproven.
            (out / "STOPPED").write_text(f"deadline exceeded; PID {p.pid}; do not retry GPU work\n")
            emit("stage", name=name, status="TIMEOUT", pid=p.pid, log=str(log))
            raise RuntimeError("deadline exceeded; child not killed; inspect manually")
    emit("stage", name=name, status="PASS" if rc == 0 else
         "BLOCKED" if rc == 77 else "FAIL", rc=rc, log=str(log))
    if rc not in (0, 77):
        raise RuntimeError(f"{name} failed: exit {rc}; stop GPU work")
    health()
    return rc

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bdf", action="append", type=bdf, required=True)
    p.add_argument("--driver", choices=("stock", "nvdriver"), required=True)
    p.add_argument("--stage", choices=("snapshot", "single", "multi"), default="snapshot")
    p.add_argument("--output", type=Path)
    p.add_argument("--driver-commit", help="operator-supplied source commit, not binary attestation")
    p.add_argument("--expect-gen", type=int, choices=(1, 2, 3))
    p.add_argument("--require-p2p", action="store_true")
    p.add_argument("--nccl", choices=("off", "host", "native", "both"), default="off")
    p.add_argument("--timeout", type=int, default=45)
    p.add_argument("--ack-risk", action="store_true")
    p.add_argument("--worker", choices=("nvml", "single", "peer", "nccl"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if len(set(a.bdf)) != len(a.bdf) or not 1 <= len(a.bdf) <= 3:
        p.error("select 1-3 distinct P102 BDFs")
    if a.worker:
        if not a.ack_risk:
            p.error("worker requires --ack-risk")
        health()
        check_driver(a.bdf, a.driver)
        return worker(a)
    if a.stage == "single" and len(a.bdf) != 1 or a.stage == "multi" and len(a.bdf) < 2:
        p.error("single needs one BDF; multi needs two or three")
    if a.nccl != "off" and a.stage != "multi":
        p.error("NCCL requires multi")
    if a.stage != "single" and a.expect_gen:
        p.error("--expect-gen requires single")
    if a.stage != "multi" and a.require_p2p:
        p.error("--require-p2p requires multi")
    if not 5 <= a.timeout <= 300:
        p.error("timeout must be 5-300 seconds")
    if a.stage != "snapshot" and (not a.ack_risk or not a.output):
        p.error("live probes require --ack-risk and a new --output directory")
    if a.stage != "snapshot" and a.driver == "nvdriver" and not re.fullmatch(
        r"[0-9a-fA-F]{40}", a.driver_commit or ""
    ):
        p.error("record full candidate source commit with --driver-commit")
    lock = None
    if a.stage != "snapshot":
        lock = os.open(f"/tmp/nvdriver-p102-validation-{os.getuid()}.lock",
                       os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another validation probe is still running; do not retry")
        a.lockfd = lock
    health()
    initial = snapshot(a.bdf) if a.stage == "snapshot" else check_driver(a.bdf, a.driver)
    meta = {"uname": os.uname().release, "driver": a.driver,
            "source_commit_operator": a.driver_commit, "initial": initial,
            "taint": health(), "module_version": read(RS / "version"),
            "module_srcversion": read(RS / "srcversion"),
            "parameters": {k: read(RS / "parameters" / k) for k in
                           ("force_pcie_gen", "force_pcie_gen_map", "driver_version")},
            "kernel_log": kernel_log()}
    if not a.output:
        emit("snapshot", **meta)
        return 0
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "before.json").write_text(json.dumps(meta, indent=2))
    if a.stage == "snapshot":
        emit("snapshot", output=str(a.output))
        return 0
    blocked = False
    rc = 1
    try:
        run_child(a, a.output, "nvml")
        if a.stage == "single":
            run_child(a, a.output, "single")
        else:
            run_child(a, a.output, "peer")
            for mode in ("host", "native"):
                if a.nccl in (mode, "both"):
                    blocked |= run_child(a, a.output, "nccl", {
                        "NCCL_P2P_DISABLE": "1" if mode == "host" else "0",
                        "NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "INFO"}) == 77
        rc = 77 if blocked else 0
    finally:
        # Metadata only: do not open GPU nodes after a failure.
        try:
            (a.output / "after.json").write_text(json.dumps(
                {"links": links(a.bdf), "kernel_log": kernel_log(),
                 "snapshot": snapshot(a.bdf) if rc in (0, 77) else None}, indent=2))
        except Exception as exc:
            emit("after_capture_failed", reason=str(exc))
        emit("result", status="PASS" if rc == 0 else "BLOCKED" if rc == 77 else "FAIL",
             output=str(a.output))
        if lock is not None:
            os.close(lock)
    return rc

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        emit("error", reason=str(exc))
        sys.exit(1)
