"""ACE-Step launcher for upstream releases lacking CUDA dtype override.

The compatibility patch is in-process only; the upstream checkout is not edited.
"""
import ast
import inspect
import os
from pathlib import Path
import sys
import textwrap

def add_cuda_float32_override(source):
    source=textwrap.dedent(source)
    if "ACESTEP_DTYPE" in source:
        return None  # Upstream already implements an override; do not replace it.
    anchor='elif resolved_device == "cuda":'
    lines=source.splitlines(keepends=True)
    matches=[i for i,line in enumerate(lines) if line.strip()==anchor]
    if len(matches)!=1:
        raise RuntimeError("ACE-Step CUDA initialization changed; refusing an unverified precision patch. Try CPU only or update the compatibility launcher.")
    index=matches[0]
    indent=lines[index][:len(lines[index])-len(lines[index].lstrip())]
    lines[index:index]=[
        indent+'elif resolved_device == "cuda" and os.environ.get("ACESTEP_DTYPE","").strip().lower() in ("float32","float16"):\n',
        indent+'    self.dtype = getattr(torch,os.environ.get("ACESTEP_DTYPE","").strip().lower())\n',
        indent+'    logger.info(f"[initialize_service] AI Producer compatibility: using {self.dtype} on CUDA")\n',
    ]
    patched="".join(lines)
    ast.parse(patched)
    return patched

def configure_cuda_float32():
    if os.environ.get("ACESTEP_DTYPE","").lower() not in ("float32","float16"):
        return
    from acestep.core.generation.handler import init_service_orchestrator as module
    cls=module.InitServiceOrchestratorMixin
    original=cls.initialize_service
    source=add_cuda_float32_override(inspect.getsource(original))
    if source is None:
        print("[AI Producer] Upstream ACESTEP_DTYPE override detected; "+os.environ["ACESTEP_DTYPE"]+" requested.",flush=True)
        return
    namespace={}
    exec(compile(source,inspect.getsourcefile(original) or "<ace_compat>","exec"),module.__dict__,namespace)
    cls.initialize_service=namespace["initialize_service"]
    print("[AI Producer] CUDA "+os.environ["ACESTEP_DTYPE"]+" compatibility override enabled (in-memory, no upstream edits).",flush=True)

def main():
    sys.path.insert(0,str(Path.cwd()))
    if os.environ.get("ACESTEP_DEVICE","").lower()!="cpu":
        configure_cuda_float32()
    from acestep import api_server
    timeout=int(os.environ.get("ACESTEP_GENERATION_TIMEOUT","7200"))
    if hasattr(api_server,"TASK_TIMEOUT_SECONDS"):
        api_server.TASK_TIMEOUT_SECONDS=timeout+300
        # Route setup captures the constant when create_app runs at import.
        api_server.app=api_server.create_app()
        print(f"[AI Producer] API deadline: {timeout+300}s; generation deadline: {timeout}s",flush=True)
    else:
        print("[AI Producer] API timeout constant unavailable in this upstream version; verify API deadline.",flush=True)
    api_server.main()

if __name__=="__main__":
    main()
