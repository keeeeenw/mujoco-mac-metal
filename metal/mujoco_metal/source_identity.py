"""Identity and default ownership factory for an immutable native package.

The digest uses actual local source bytes and the native receipt image. It is
producer metadata, not a numerical input or a claim of qualification. Plans
retain their normal source-completeness, ownership, and capacity checks.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache(maxsize=1)
def producing_source_seal():
    root = Path(__file__).resolve().parent
    names = json.loads((root / '_producer_sources.json').read_text())
    if (type(names) is not list or not names or names != sorted(set(names)) or
            any(type(name) is not str or not name or
                Path(name).is_absolute() or '..' in Path(name).parts
                for name in names)):
        raise ImportError('native package source inventory is invalid')
    sources = {}
    for name in names:
        path = root / name
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ImportError('native package source resource is missing or external')
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    image = root / '_original013_owned_storage_key.cpython-312-darwin.so'
    if not image.is_file() or not image.resolve().is_relative_to(root):
        raise ImportError('native package receipt image is missing or external')
    payload = dict(sources=sources,
                   receipt_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def construction_source():
    from .operation_source_plans import make_original013_constructor_source
    return make_original013_constructor_source(producing_source_seal())


@lru_cache(maxsize=128)
def _compile_shader_cached(compiler, source: str):
    return compiler(source)


def compile_metal_shader(source: str, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    return _compile_shader_cached(torch_module.mps.compile_shader, source)
