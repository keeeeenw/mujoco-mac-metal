"""Private immutable receipt binding; import/layout only is not native admission.

No compiler, tensor/storage factory, physical operation or fallback runs here.
The image and all dependencies remain frozen by the separate producing guard.
"""
from pathlib import Path
import hashlib
import importlib

_IMAGE_NAME = '_original013_owned_storage_key.cpython-312-darwin.so'
_IMAGE_SHA256 = '125fe935b16ad4055551e9b0a13ac549245d9aaef86e82ee3966e0d82d64ef23'
_LAYOUT = {'key_size': 32, 'weak_size': 8, 'weak_align': 8, 'payload_offset': 24, 'pointer_size': 8, 'hash_size': 8, 'python_version_hex': 51121648}
_image = Path(__file__).resolve().with_name(_IMAGE_NAME)
if hashlib.sha256(_image.read_bytes()).hexdigest() != _IMAGE_SHA256:
    raise ImportError('reviewed owned-storage receipt image hash differs')
_native = importlib.import_module('._original013_owned_storage_key', __package__)
if Path(_native.__file__).resolve() != _image or hashlib.sha256(_image.read_bytes()).hexdigest() != _IMAGE_SHA256:
    raise ImportError('owned-storage receipt loaded from a different image')
if _native.abi_info() != _LAYOUT:
    raise ImportError('owned-storage receipt layout differs from producing review')
OwnedStorageKey = _native.OwnedStorageKey
if OwnedStorageKey.__basicsize__ != _LAYOUT['key_size'] or OwnedStorageKey.__dictoffset__ or OwnedStorageKey.__weakrefoffset__:
    raise ImportError('owned-storage receipt Python class layout differs')
create_storage_key = _native.create_storage_key
