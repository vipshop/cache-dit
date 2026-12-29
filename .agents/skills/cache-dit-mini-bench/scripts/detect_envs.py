"""Portable conda env / dependency / cuDNN / local model discovery helpers (stdlib only).

Never hardcodes conda installation paths or model directories: resolves env prefixes from
`conda env list --json` (supports custom env directories), probes packages via target env's
`importlib.metadata` without heavy CUDA imports, and globs site-packages for libcudnn.

Subcommands:
  resolve    --name cdit
  check      --python /path/to/env/bin/python --preset cache-dit   (or --packages torch,cache-dit)
  cudnn-lib  --python /path/to/env/bin/python [--search-dir <extra_cudnn_root> ...]
  find-model --repo-id MiniMaxAI/MiniMax-H3 [--search-dir /data/models ...]
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

PRESETS = {
  "cache-dit": ["torch", "cache-dit", "diffusers", "transformers"],
  "sglang": ["torch", "sglang", "cache-dit"],
  "vllm": ["torch", "vllm", "vllm-omni", "cache-dit"],
  "metrics": ["numpy", "scikit-image", "pillow", "matplotlib"],
}
EXTRA_PACKAGES = {
  "cache-dit": ["ffpa-attn", "torchao", "av", "soundfile"],
  "sglang": ["sageattention", "sageattn3", "transformers"],
  "vllm": ["sageattention", "nvidia-cudnn-cu13", "nvidia-cudnn-cu12", "transformers"],
  "metrics": ["scipy", "imageio-ffmpeg"],
}


def conda_exe():
  """Locate conda executable via CONDA_EXE env or PATH.

  :returns: Path to conda executable.
  """
  exe = os.environ.get("CONDA_EXE") or shutil.which("conda")
  if not exe:
    raise RuntimeError(
      "conda not found on PATH and CONDA_EXE is unset; install conda or set CONDA_EXE")
  return exe


def list_conda_envs():
  """Query conda for all known environments using its JSON output.

  :returns: List of env dicts (each containing 'prefix' and optional 'name' from conda).
  """
  out = subprocess.run(
    [conda_exe(), "env", "list", "--json"],
    check=True,
    capture_output=True,
    text=True,
  ).stdout
  data = json.loads(out)
  details = data.get("envs_details") or {}
  envs = []
  for p in data.get("envs", []):
    name = (details.get(p) or {}).get("name")
    if not name:
      name = Path(p).name if Path(p).parent.name == "envs" else "base"
    envs.append({"prefix": p, "name": name})
  return envs


def resolve_env(name):
  """Resolve an env name to its real prefix and bin/python without assuming envs root.

  :param name: Conda environment name (including 'base' or custom env-dir names).
  :returns: Dict with exists, prefix, python, bin_dir and all_prefixes fields.
  """
  matches = [
    e["prefix"] for e in list_conda_envs()
    if Path(e["prefix"]).name == name or e.get("name") == name
  ]
  if not matches:
    return {"name": name, "exists": False, "prefix": None, "python": None, "all_prefixes": []}
  found = matches[0]
  py = str(Path(found) / "bin" / "python")
  return {
    "name": name,
    "exists": True,
    "prefix": found,
    "python": py if Path(py).exists() else None,
    "bin_dir": str(Path(found) / "bin"),
    "all_prefixes": matches,
  }


def probe_packages(python, packages):
  """Run a metadata-only probe inside the target python environment.

  Uses importlib.metadata and find_spec so torch/CUDA and sglang/vllm runtimes are NOT imported
  during probing (safe, fast, no GPU side effects).

  :param python: Absolute path to target environment's python executable.
  :param packages: Distribution names to check (e.g. ['torch', 'cache-dit']).
  :returns: Dict package_name -> {'version': str_or_None, 'module_found': bool}.
  """
  code = ("import json, sys, re, importlib.metadata as md, importlib.util as u\n"
          "pkgs = json.loads(sys.argv[1])\n"
          "imap = {'pillow': 'PIL', 'scikit-image': 'skimage', 'opencv-python': 'cv2'}\n"
          "out = {}\n"
          "for p in pkgs:\n"
          "  dist = re.split(r'[=<>!~\\[]', p, 1)[0].strip()\n"
          "  mod = imap.get(dist.lower(), dist.replace('-', '_'))\n"
          "  if dist.lower().startswith('nvidia-'):\n"
          "    mod = None\n"
          "  try:\n"
          "    ver = md.version(dist)\n"
          "  except Exception:\n"
          "    ver = None\n"
          "  try:\n"
          "    found = (u.find_spec(mod) is not None) if mod else (ver is not None)\n"
          "  except Exception:\n"
          "    found = False\n"
          "  out[p] = {'version': ver, 'module_found': bool(found)}\n"
          "print(json.dumps(out))\n")
  res = subprocess.run([python, "-c", code, json.dumps(packages)],
                       check=True,
                       capture_output=True,
                       text=True)
  return json.loads(res.stdout.strip().splitlines()[-1])


def check_env(python, preset=None, packages=None):
  """Check whether an env's python works and report package versions and core readiness.

  :param python: Target environment's python executable path.
  :param preset: Optional preset name ('cache-dit', 'sglang', 'vllm', 'metrics').
  :param packages: Optional explicit list of extra package names to check.
  :returns: Dict with python info, package probe results and core_missing list.
  """
  if not Path(python).exists():
    return {
      "python": python,
      "exists": False,
      "core_missing": list(packages or PRESETS.get(preset or "", []))
    }
  req = list(PRESETS.get(preset, []))
  for p in packages or []:
    if p not in req:
      req.append(p)
  info_pkgs = list(req)
  for p in EXTRA_PACKAGES.get(preset, []):
    if p not in info_pkgs:
      info_pkgs.append(p)
  info = probe_packages(python, info_pkgs)
  missing = [p for p in req if info[p]["version"] is None]
  ver_out = subprocess.run([python, "-c", "import sys; print(sys.version.split()[0])"],
                           check=True,
                           capture_output=True,
                           text=True).stdout.strip()
  return {
    "python": str(Path(python).resolve()),
    "exists": True,
    "python_version": ver_out,
    "preset": preset,
    "packages": info,
    "core_missing": missing,
    "reusable_candidate": not missing,
  }


def _ver_key(ver_str):
  parts = []
  for tok in str(ver_str or "0").split("."):
    digits = ""
    for ch in tok:
      if ch.isdigit():
        digits += ch
      else:
        break
    parts.append(int(digits or 0))
  return tuple(parts)


def find_cudnn_lib(python, search_dirs=None):
  """Locate libcudnn.so candidate directories for a target env without hardcoded paths.

  Searches (in priority order): explicit ``search_dirs``, env-local overrides such as
  ``<env_prefix>/*/nvidia/cudnn*`` (e.g. a pip --target runtime dir), and the env's site-packages.
  Within the same tier, higher nvidia_cudnn dist versions come first. All distinct candidate
  directories are returned in ``candidates`` so callers can pick explicitly.

  :param python: Target environment's python executable path.
  :param search_dirs: Optional extra roots to search first (each containing nvidia/cudnn or libcudnn).
  :returns: Dict with cudnn_lib_dir, libcudnn_so, version, candidates and note fields.
  """
  code = ("import json, sys, sysconfig\n"
          "print(json.dumps([sysconfig.get_paths()['purelib'], sys.prefix]))\n")
  res = subprocess.run([python, "-c", code], check=True, capture_output=True, text=True)
  purelib, env_prefix = json.loads(res.stdout.strip().splitlines()[-1])
  roots = [(Path(d), 0) for d in (search_dirs or [])]
  roots += [(Path(env_prefix), 1), (Path(purelib), 2)]

  found = {}
  for root, tier in roots:
    if not root.is_dir():
      continue
    install_roots = [root] + [p for p in root.iterdir() if p.is_dir()]
    dist_vers = {}
    for ir in install_roots:
      for di in ir.glob("nvidia_cudnn_cu*.dist-info"):
        meta = di / "METADATA"
        ver = None
        if meta.is_file():
          for ln in meta.read_text(errors="ignore").splitlines():
            if ln.startswith("Version:"):
              ver = ln.split(":", 1)[1].strip()
              break
        if ver:
          dist_vers[ir.resolve()] = ver
    so_hits = (list(root.glob("libcudnn.so.9")) +
               list(root.glob("nvidia/cudnn*/**/libcudnn.so.9")) +
               list(root.glob("*/nvidia/cudnn*/**/libcudnn.so.9")))
    if not so_hits:
      so_hits = (list(root.glob("nvidia/cudnn*/**/libcudnn.so.*")) +
                 list(root.glob("*/nvidia/cudnn*/**/libcudnn.so.*")))
    for so in so_hits:
      sores = so.resolve()
      lib_dir = sores.parent
      if lib_dir in found and found[lib_dir]["tier"] <= tier:
        continue
      ver_matches = [(len(str(irr)), dist_vers[irr]) for irr in dist_vers if irr in sores.parents]
      ver = max(ver_matches)[1] if ver_matches else None
      found[lib_dir] = {
        "dir": str(lib_dir),
        "libcudnn_so": str(sores),
        "version": ver,
        "tier": tier
      }

  ordered = sorted(found.values(),
                   key=lambda c: (c["tier"], tuple(-x for x in _ver_key(c["version"]))))
  candidates = [{
    "dir": c["dir"],
    "libcudnn_so": c["libcudnn_so"],
    "version": c["version"]
  } for c in ordered]
  best = candidates[0] if candidates else {}
  note = None
  if len(candidates) > 1:
    note = (
      "Multiple cuDNN candidates found; pass --search-dir <preferred_root> to pick one explicitly."
      " Candidates: " + ", ".join(f"{c['version'] or '?'} @ {c['dir']}" for c in candidates))
  return {
    "cudnn_lib_dir": best.get("dir"),
    "libcudnn_so": best.get("libcudnn_so"),
    "version": best.get("version"),
    "site_packages": purelib,
    "candidates": candidates,
    "note": note,
  }


def find_local_model(repo_id, search_dirs):
  """Search explicit local model root directories for a downloaded repo directory.

  Checks HF_MODELS_DIR (if set), search_dirs arguments, and standard HF hub cache layout (models--
  org--name/snapshots/*), returning the first directory containing model_index.json (or config.json
  for non-diffusers repos). Never downloads anything by itself.

  :param repo_id: Hugging Face repo id (e.g. 'MiniMaxAI/MiniMax-H3') or local folder name.
  :param search_dirs: Candidate root directories to inspect.
  :returns: Dict with found directory (or None) and suggested download command when missing.
  """
  roots = []
  if os.environ.get("HF_MODELS_DIR"):
    roots.append(Path(os.environ["HF_MODELS_DIR"]))
  for d in search_dirs or []:
    roots.append(Path(d))

  leaf = repo_id.rstrip("/").split("/")[-1]
  for r in roots:
    for cand in (r / repo_id, r / leaf):
      if (cand / "model_index.json").exists() or (cand / "config.json").exists():
        return {"repo_id": repo_id, "found": str(cand.resolve()), "local": True}
  # Also check HF_HOME / default hub cache snapshots
  hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
  hub = hf_home / "hub"
  if "/" in repo_id and hub.is_dir():
    snaps = sorted((hub / ("models--" + repo_id.replace("/", "--")) / "snapshots").glob("*"))
    for s in reversed(snaps):
      if (s / "model_index.json").exists() or (s / "config.json").exists():
        return {"repo_id": repo_id, "found": str(s.resolve()), "local": True}
  target_root = str(roots[0]) if roots else "<MODELS_DIR>"
  return {
    "repo_id": repo_id,
    "found": None,
    "local": False,
    "download_hint": f"hf download {repo_id} --local-dir {Path(target_root) / leaf}",
  }


def main():
  """CLI entry point for environment and model discovery subcommands."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_res = sub.add_parser("resolve", help="Resolve conda env prefix and bin/python by name")
  p_res.add_argument("--name", required=True, help="Conda environment name")

  p_chk = sub.add_parser("check",
                         help="Probe package versions in an env without importing CUDA libs")
  p_chk.add_argument("--python", required=True, help="Target env python executable")
  p_chk.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None)
  p_chk.add_argument("--packages", default="", help="Comma-separated extra distribution names")

  p_cud = sub.add_parser(
    "cudnn-lib", help="Find libcudnn.so.9 candidates in site-packages and env-local overrides")
  p_cud.add_argument("--python", required=True, help="Target env python executable")
  p_cud.add_argument(
    "--search-dir",
    action="append",
    default=[],
    help="Extra root dir to search first (repeatable; e.g. <env>/omni-cudnn-runtime)")

  p_mod = sub.add_parser("find-model", help="Search local dirs for an already downloaded model")
  p_mod.add_argument("--repo-id", required=True, help="HF repo id or folder name")
  p_mod.add_argument("--search-dir",
                     action="append",
                     default=[],
                     help="Extra root dir (repeatable)")

  args = parser.parse_args()
  if args.cmd == "resolve":
    out = resolve_env(args.name)
  elif args.cmd == "check":
    pkgs = [x.strip() for x in args.packages.split(",") if x.strip()]
    out = check_env(args.python, args.preset, pkgs)
  elif args.cmd == "cudnn-lib":
    out = find_cudnn_lib(args.python, args.search_dir)
  else:
    out = find_local_model(args.repo_id, args.search_dir)
  print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
