"""Pin the installed runtime dependency closure, excluding training/experiment extras."""
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT=Path(__file__).resolve().parents[1]
DIRECT=['numpy','torch','keras','transformers','huggingface-hub','openai','scipy']


def main():
    packages={}; pending=DIRECT.copy(); conflicts=[]
    while pending:
        name=canonicalize_name(pending.pop())
        if name in packages: continue
        distribution=metadata.distribution(name)
        packages[name]=distribution.version
        for spec in distribution.requires or []:
            req=Requirement(spec)
            if req.marker and not req.marker.evaluate({'extra':''}): continue
            installed=metadata.version(req.name)
            if installed not in req.specifier:
                conflicts.append(dict(package=name,requirement=str(req),installed=installed))
            pending.append(req.name)
    if conflicts: raise RuntimeError(f'Installed dependency conflicts: {conflicts}')
    lines=['# Windows x64 / Python 3.11; installed runtime closure audited by demo/audit_environment.py',
           '# CPU-only PyTorch is intentional. No CUDA, training, clustering or sentence-transformers extra.',
           '--extra-index-url https://download.pytorch.org/whl/cpu',
           *[f'{name}=={version}' for name,version in sorted(packages.items())]]
    (ROOT/'requirements-demo.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    audit=dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),
               direct_runtime_packages=DIRECT,installed_runtime_closure=packages,dependency_conflicts=conflicts,
               excluded='No full pip freeze: TensorFlow, sklearn/joblib, clustering, R3/R4 training and simulator packages are not needed',
               torch_cpu_build='+cpu' in packages['torch'])
    (ROOT/'demo/environment_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(dict(packages=len(packages),python=platform.python_version(),torch=packages['torch'])))


if __name__=='__main__': main()
