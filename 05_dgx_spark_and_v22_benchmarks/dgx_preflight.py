"""Check CUDA execution, native BF16 attention and the exact staged input bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = Path(os.environ.get("PAPER7_REFERENCE", ROOT.parent / "paper7_scientific_prose_rhythm"))
MANIFEST = HERE / "DGX_SPARK_UPLOAD_MANIFEST.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_device(info):
    if info["system"] != "Linux" or info["machine"] not in {"aarch64","x86_64"}:
        raise RuntimeError("Expected an ARM64 or x86_64 Linux worker")
    if info["capability"][0] < 8 or not info["bf16"] or not info["sdpa"]:
        raise RuntimeError("CUDA compute capability 8+, BF16 and working SDPA are required")
    if info["device_memory_gib"] < 90:
        raise RuntimeError("The dual-track native profile requires at least 90 GiB of device-visible memory")
    info["sm"] = "sm_" + "".join(map(str,info["capability"]))
    info["gb10"] = info["machine"] == "aarch64" and info["capability"] == [12,1] and "GB10" in info["name"].upper()
    return info


def hardware(simulate=False):
    if simulate:
        return validate_device(dict(system="Linux",machine="aarch64",capability=[12,1],name="NVIDIA GB10",
                               device_memory_gib=128.,host_memory_gib=128.,bf16=True,sdpa=True,simulated=True))
    import importlib
    sys.path.insert(0,str(ROOT))
    torch = importlib.import_module("sciedit_env.nli_gate").require_cloud_gpu()
    with torch.inference_mode():
        q = torch.ones((1,1,8,16),dtype=torch.bfloat16,device="cuda")
        y = torch.nn.functional.scaled_dot_product_attention(q,q,q)
        sdpa = torch.allclose(y,q) and y.dtype==q.dtype
    p = torch.cuda.get_device_properties(0)
    return validate_device(dict(system=platform.system(),machine=platform.machine(),name=p.name,
                           capability=list(torch.cuda.get_device_capability()), bf16=torch.cuda.is_bf16_supported(),
                           host_memory_gib=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")/2**30,
                           device_memory_gib=p.total_memory/2**30,sdpa=sdpa,simulated=False))


def verify_files(manifest, project=ROOT, reference=REFERENCE, data=None):
    roots = {"project":project, "reference":reference}
    counts = {}
    for group, entries in manifest["sha256"].items():
        for name, expected in entries.items():
            path = roots[group]/name
            if data is not None and group == "project" and name.startswith("data/"):
                path = data/Path(name).relative_to("data")
            if digest(path) != expected:
                raise ValueError(f"Digest mismatch: {group}/{name}")
        counts[group] = len(entries)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run-validate", action="store_true")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--paper7-root", type=Path, default=REFERENCE)
    p.add_argument("--data", type=Path, default=ROOT/"data")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    print(json.dumps(dict(device=hardware(args.dry_run_validate),
                          verified_files=verify_files(manifest,reference=args.paper7_root,data=args.data))))


if __name__ == "__main__":
    main()
