# Physical P102-100 validation / upstream #397

This branch is a **test-only** addition to Andy-Mask/nvdriver. It is not a
driver build, does not merge a driver PR, and does not claim Pascal parity.
The harness can be run against stock or an independently built replacement
without changing the installed driver itself.

## Scope and pinned candidate

- Upstream request: https://github.com/nvdriver/nvdriver/issues/397#issuecomment-7425753241
- PCIe retraining: https://github.com/nvdriver/nvdriver/pull/524
- GP102 CUDA runtime: https://github.com/nvdriver/nvdriver/pull/545
- P2P (separate development): https://github.com/nvdriver/nvdriver/pull/529
- Known recovery failure: https://github.com/nvdriver/nvdriver/issues/996
- Combined PCIe/CUDA candidate (verified branch head at preparation):
  https://github.com/randomchaos7800-hub/nvdriver/tree/pcie-retrain-on-545
  commit b4ab8c6943f9eafdff575ee6788e71c6582e4600.
  This pin is evidence of the tested source, not a claim that PR #529 is included.
  Recheck open PRs and candidate instructions before installing anything.

Target: disposable Ubuntu KVM guest, one to three physical 10de:1b07 GPUs,
SM 6.1, 10 GiB each. Example BDFs are guest addresses; verify them on the
actual guest. Host physical PCI addresses differ. Never run these probes on
the Proxmox host or a GPU serving users. Preserve an independently bootable
stock-driver environment and a working hypervisor console. Shut down the
inference workload manually before live testing; do not make a reset/rebind
experiment on a production VM. Driver loading, unloading, module parameters
and recovery are deliberately manual. Follow upstream AGENTS.md and the
candidate's build/validation instructions (including tools/validate_all.sh).
Do not use install.sh merely to collect a baseline.

## Prerequisites

Python 3, pciutils (lspci), nvidia-smi, the installed proprietary userspace
libcuda.so.1 matching the candidate, working device nodes, and readable kernel
logs (sudo -v if needed; the script requests only noninteractive read-only
dmesg/lspci). No package installation, model downloads, CUDA toolkit or nvcc
are performed by the harness. NCCL tests additionally require the existing
libnccl.so.2 in the library search path. Do not mix stock and replacement
kernel drivers. If the replacement requires an RM namespace launcher, use
the candidate's documented working environment and verify the binding;
this harness does not mount aliases or create device nodes.

Before live probes, verify that all GPU users are stopped, monitoring/cooling
are operational and a clean recovery path exists. A timeout, oops, stuck task,
wrong output or API error is a stop signal. A timeout leaves the child alone
(no forced kill or retry); a STOPPED file records its PID. An advisory lock
prevents concurrent harness runs by the same UID while that child holds it.
A deadline cannot guarantee that a wedged kernel is recoverable. Do not
retry even if the child later exits. Save evidence from the hypervisor
console if needed; recovery/reboot is an explicit operator decision.

## Phase 0: offline verification

Run from the test-only checkout:

    python3 -m py_compile tools/p102_physical_validation.py
    python3 tools/p102_physical_validation.py --help
    python3 -m unittest discover -s tests/hardware -p test_p102_physical_validation.py

These commands must pass before any live run. They do not prove GPU support.

## Phase 1: original driver baseline

Collect read-only PCI inventory before the first GPU API open:

    sudo -v
    python3 tools/p102_physical_validation.py --driver stock \
      --bdf 0000:01:00.0 --bdf 0000:02:00.0 --bdf 0000:03:00.0 \
      --stage snapshot --output /tmp/p102-stock-before

Run one device at a time (repeat with separate output dirs for 02:00.0 and
03:00.0, only if the previous run passed):

    python3 tools/p102_physical_validation.py --driver stock \
      --bdf 0000:01:00.0 --stage single --ack-risk \
      --output /tmp/p102-stock-single-01

This checks NVML BDF and VRAM, CUDA enumeration and SM 6.1, primary context,
exact PTX output, pinned H2D/D2H throughput and actual PCIe speed observed
around transfers. The CUDA probe uses 16 MiB transfers, not a stress burn.
Do not assume the stock card is Gen1 under load; measure it.

After all selected single-GPU tests pass, establish the multi-GPU baseline:

    python3 tools/p102_physical_validation.py --driver stock \
      --bdf 0000:01:00.0 --bdf 0000:02:00.0 \
      --stage multi --nccl host --ack-risk \
      --output /tmp/p102-stock-two

Repeat on all three GPUs with a fresh directory, if the two-card run is clean:

    python3 tools/p102_physical_validation.py --driver stock \
      --bdf 0000:01:00.0 --bdf 0000:02:00.0 --bdf 0000:03:00.0 \
      --stage multi --nccl both --ack-risk --timeout 90 \
      --output /tmp/p102-stock-three

P2P unavailable is reported explicitly, not treated as passing direct P2P.
No --require-p2p for the stock baseline. NCCL "host" sets NCCL_P2P_DISABLE=1;
"native" sets it to 0 and lets NCCL select a transport. Neither setting
alone proves the route; inspect NCCL INFO logs for P2P, SHM or Socket.
NCCL checks exact rank sums of int32 arrays (1024 and 1048576 elements).
A missing NCCL library produces BLOCKED (exit 77), not a pass.

## Phase 2: replacement driver / PCIe (#397)

Prepare the independently built, validated candidate in a disposable guest.
Do not load a second driver on a GPU touched by stock in the same boot.
Use a clean boot and an explicit, reviewed driver configuration. For the first
run, restrict the driver to one selected P102 using candidate instructions.
Record the actual source SHA, module binary hash, kernel version, userspace
version, PCI target and module parameters. The harness records the supplied
SHA as operator provenance only, not as attestation of the loaded binary.

For #524, the upstream parameters are force_pcie_gen=1 (Gen1 control),
force_pcie_gen=0 (automatic), force_pcie_gen=2 and force_pcie_gen=3.
Requests are clamped to hardware/bridge capabilities. A per-device map entry
of 0 disables new retraining, unlike the global auto setting.
Do NOT write PCI configuration with setpci, force sysfs resets, bypass
advertised speed caps, or automatically change settings from this harness.

Use separate clean, manually prepared runs for Gen1, auto, Gen2 and Gen3
on the first P102, in that order. Proceed only after previous stages
complete cleanly and the operator has verified driver recovery.

Example probe when the candidate is already loaded in auto mode:

    python3 tools/p102_physical_validation.py --driver nvdriver \
      --driver-commit b4ab8c6943f9eafdff575ee6788e71c6582e4600 \
      --bdf 0000:01:00.0 --stage single --ack-risk \
      --output /tmp/p102-nvdriver-auto-01

For a manually configured Gen2 or Gen3 run, add --expect-gen 2 or
--expect-gen 3 to assert that the requested speed was actually observed
in transfer samples. Use a fresh output directory for each mode.
A clamped or unavailable speed is useful negative evidence for #397,
not permission to override a hardware cap. If virtual sysfs does not
expose real speed, omit the assertion and report the limitation.
After the operator safely unloads the replacement, run the read-only
snapshot again to capture restoration, not a live CUDA probe.
On the Proxmox host record the physical GPU and upstream bridge LnkCap/LnkSta
with read-only lspci -D -vv before, under guest load and after; use the actual
host BDF mapping. Guest bridge configuration may be virtualized.

## Phase 3: multi-GPU replacement

Only after all individual cards pass and the candidate is confirmed ready for
multi-device use, use --stage multi on two selected BDFs and later three.
Start with --nccl host; then run --nccl native with a new directory.
The script queries all ordered P2P pairs and tests supported directions by
direct PTX peer reads and verified cuMemcpyPeer copies. Pass --require-p2p
only when claiming every pair must work; it will fail before NCCL if any
pair is unavailable. Do not infer direct P2P from a successful NCCL fallback.
The pinned PCIe/CUDA candidate may lack working peer access; any later P2P
candidate must be identified by its own exact commit and separately qualified.

## Phase 4: optional llama.cpp (only after the preceding gates)

The small probes do not establish llama.cpp parity. Use the already installed
CUDA SM61 build and existing local GGUF, without downloading anything.
Only with all three GPUs selected and no other workloads, record the
exact llama.cpp commit, model SHA256/quant, driver SHA and flags.
For a build whose --help supports tensor split, example (operator-run):

    GGML_CUDA_ALLREDUCE=nccl CUDA_DEVICE_ORDER=PCI_BUS_ID \
      timeout 180 /path/to/llama-bench -m /path/to/existing-model.gguf \
      -ngl all -sm tensor -ts 1,1,1 -p 512 -n 64 -r 1 -o json

Check the installed CLI's flags first, then compare stock and replacement
with identical options. This is a performance probe, not output parity.
For correctness use the same fixed prompt, temperature 0, seed and output
length on stock and replacement (existing tools/llama_cpp_parity.py can
help with a locally available model but does not itself enforce tensor split).
Do not launch a long production model or 128K context before short tests pass.
A command deadline is not a guarantee of safe GPU process recovery.

## Evidence and reporting

Every live run writes before.json, individual worker logs and after.json.
A failure stops further GPU opens; after a failed probe only read-only
sysfs and kernel log evidence is attempted. Kernel logs are filtered
snapshots of the current boot, not automatically a delta. Compare them
and report the relevant lines with timestamps. The PCI link-width fields
and privileged lspci capability lines are captured where available.

For #397 report in English: physical 10de:1b07, board/VBIOS version (from
existing safe inventory), kernel/userspace/module source and parameter
values, VM vs host BDF/bridge, LnkCap/LnkSta before/under load/after unload,
4c470250 and 4c470251 notes, actual H2D/D2H GB/s, observed errors and whether
recovery worked. State separately NVML, CUDA, direct P2P and NCCL outcomes.
Include the original logs only after reviewing/redacting unrelated sensitive
details. Never upload full kernel logs, raw VBIOS, credentials, or model
files automatically. A PASS is limited to the exact checks executed.
No test in this package performs a forced crash/recovery or certifies long
term stability. The physical tests are not part of unattended CI.
