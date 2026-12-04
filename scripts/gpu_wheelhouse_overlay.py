#!/usr/bin/env python3
"""Pack and restore verified, offline PYTHONPATH overlays on Linux GPUs."""
import argparse
from contextlib import ExitStack
import csv
import ctypes
from dataclasses import asdict, dataclass
from email.parser import BytesParser
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from zipfile import BadZipFile, ZipFile, ZipInfo

SCHEMA = 'portia-gpu-wheelhouse-overlay-v1'
MANIFEST = 'OVERLAY_MANIFEST.json'
STAMP = 'OVERLAY_STAMP.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def shared_object(name):
    return re.search(r'\.so(?:\.[0-9]+)*$', name) is not None


@cache
def interpreter_elf():
    # The running Linux interpreter supplies the actual ELF class, byte order and e_machine.
    with open('/proc/self/exe', 'rb') as stream:
        header = stream.read(64)
    require(header[:4] == b'\x7fELF', 'expected a Linux ELF interpreter')
    return header


def check_elf(name, header):
    host = interpreter_elf()
    valid = (len(header) >= (64 if host[4] == 2 else 52) and header[:7] == host[:7]
             and header[7] in (0, 3) and header[18:20] == host[18:20]
             and int.from_bytes(header[16:18], sys.byteorder) == 3)
    require(valid, f'native ELF platform mismatch: {name}')


def digest_file(stream, output=None, name=''):
    h = hashlib.sha256()
    size = 0
    block = stream.read(1024 * 1024)
    if shared_object(name):
        check_elf(name, block[:64])
    while block:
        size += len(block)
        h.update(block)
        if output is not None:
            output.write(block)
        block = stream.read(1024 * 1024)
    return dict(size_bytes=size, sha256=h.hexdigest())


@dataclass(frozen=True)
class AbiTag:
    python_cp: str
    torch_mm: str
    cuda_mm: str
    sm_arch: str

    def __post_init__(self):
        for key, pattern in [('python_cp', r'cp[0-9]{2,3}'), ('torch_mm', r'none|[0-9]+\.[0-9]+'),
                             ('cuda_mm', r'cpu|[0-9]+\.[0-9]+'), ('sm_arch', r'any|sm_[0-9]{2,3}')]:
            require(re.fullmatch(pattern, getattr(self, key)), f'invalid ABI component {key}')

    def check(self, host):
        for key, value in asdict(self).items():
            if key != 'sm_arch' or value != 'any':
                require(value == getattr(host, key), f'{key} mismatch: bundle {value}, host {getattr(host, key)}')


def major_minor(version):
    match = re.match(r'^(\d+\.\d+)(?:[.+-]|$)', version)
    require(match, f'invalid version {version!r}')
    return match[1]


def abi(args):
    explicit = None
    if args.abi_json:
        raw = args.abi_json
        if not raw.lstrip().startswith('{'):
            raw = Path(raw).read_text()
        require(args.sm_arch is None, 'specify SM in explicit ABI JSON')
        explicit = AbiTag(**json.loads(raw))
        if args.command != 'restore':
            return explicit
    probed = live_abi(args)
    if explicit:
        explicit.check(probed)
    return probed


def live_abi(args):
    require(sys.implementation.name == 'cpython', 'CPython required')
    cp = f'cp{sys.version_info.major}{sys.version_info.minor}'
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != 'torch' or not args.allow_no_torch:
            raise
        return AbiTag(cp, 'none', 'cpu', args.sm_arch or 'any')
    cuda = torch.version.cuda
    sm = args.sm_arch
    if sm is None and cuda:
        major, minor = torch.cuda.get_device_capability(0)
        sm = f'sm_{major}{minor}'
    return AbiTag(cp, major_minor(torch.__version__), major_minor(cuda) if cuda else 'cpu', sm or 'any')


def safe_path(name):
    require(isinstance(name, str) and name and '\\' not in name and ':' not in name and
            all(ord(c) >= 32 for c in name) and
            all(part not in ('', '.', '..') for part in name.split('/')), f'invalid path {name!r}')
    return name


def normalize(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def base(name):
    key = normalize(name)
    return key in ('torch', 'triton', 'cuda', 'nvidia', 'functorch', 'torchgen') or key.startswith(('cuda-', 'nvidia-'))


def install_path(name):
    safe_path(name)
    top = name.split('/')[0]
    distribution = top.removesuffix('.dist-info').rsplit('-', 1)[0] if top.endswith('.dist-info') else top.split('.')[0]
    require(not base(distribution) and top not in (MANIFEST, STAMP) and
            top not in ('sitecustomize.py', 'usercustomize.py') and not top.endswith('.pth'),
            f'forbidden overlay member {name}')
    return name


class Tree:
    """Uniform directory/ZIP inventory with validated relative regular files."""
    def __init__(self, root):
        self.root = root
        self.files = set()
        directories = set()
        if isinstance(root, ZipFile):
            for entry in root.infolist():
                name = safe_path(entry.filename.removesuffix('/'))
                kind = stat.S_IFMT(entry.external_attr >> 16)
                if entry.is_dir():
                    require(kind in (0, stat.S_IFDIR), f'invalid directory {name}')
                    directories.add(name)
                    continue
                require(kind in (0, stat.S_IFREG) and name not in self.files, f'invalid ZIP member {name}')
                self.files.add(name)
        else:
            require(root.is_dir() and not root.is_symlink(), f'expected real directory {root}')
            for path in root.rglob('*'):
                name = safe_path(path.relative_to(root).as_posix())
                require(not path.is_symlink(), f'unexpected symlink {name}')
                if path.is_dir():
                    continue
                require(path.is_file(), f'unexpected non-file {name}')
                self.files.add(name)
        for name in self.files | directories:
            require(not any(str(parent) in self.files for parent in Path(name).parents), f'conflicting path {name}')
        require(not self.files & directories, 'directory/file conflict')

    def open(self, name):
        return self.root.open(name) if isinstance(self.root, ZipFile) else (self.root / name).open('rb')


def metadata(tree, name):
    with tree.open(name) as stream:
        message = BytesParser().parse(stream, headersonly=True)
    dist, version = message['Name'], message['Version']
    require(dist and version and re.fullmatch(r'[\w.-]+', dist), f'invalid distribution metadata in {name}')
    return normalize(dist), version


def compatible_python(python, binary, target):
    digits = target.removeprefix('cp')
    major, minor = int(digits[0]), int(digits[1:])
    if python == target:
        return binary in (target, 'abi3', 'none')
    match = re.fullmatch(r'(cp|py)([0-9])([0-9]*)', python)
    if not match or int(match[2]) != major or (match[3] and int(match[3]) > minor):
        return False
    if match[1] == 'py':
        return binary == 'none'
    return major == 3 and bool(match[3]) and int(match[3]) >= 2 and binary == 'abi3'


def expanded_tag(tag):
    python, binary, platform = tag.split('-')
    return {(p, b, arch) for p in python.split('.') for b in binary.split('.') for arch in platform.split('.')}


def compatible_platform(tag):
    if tag == 'any':
        return True
    native = sysconfig.get_platform().replace('-', '_').replace('.', '_')
    if tag == native:
        return True
    if not native.startswith('linux_'):
        return False
    arch = native.removeprefix('linux_')
    try:
        libc = os.confstr('CS_GNU_LIBC_VERSION')
    except (ValueError, OSError):
        libc = None
    if not libc or not libc.startswith('glibc '):
        return False
    version = tuple(map(int, libc.split()[1].split('.')[:2]))
    historical = {'manylinux1': (2, 5), 'manylinux2010': (2, 12), 'manylinux2014': (2, 17)}
    for prefix, floor in historical.items():
        if tag == f'{prefix}_{arch}':
            return version >= floor
    match = re.fullmatch(r'manylinux_(\d+)_(\d+)_(.+)', tag)
    return bool(match and match[3] == arch and version >= (int(match[1]), int(match[2])))


def check_native_name(name, target, check_platform):
    if check_platform and sys.platform.startswith('linux'):
        require(not name.endswith(('.pyd', '.dylib')), f'native platform mismatch: {name}')
    match = re.search(r'\.cpython-(\d+)([a-z]*)(?:-([^/]+))?\.so$', name)
    if match:
        require('cp' + match[1] == target and 't' not in match[2],
                f'extension incompatible with {target}: {name}')
        if check_platform and match[3]:
            require(match[3] == sysconfig.get_config_var('MULTIARCH'), f'native platform mismatch: {name}')


def wheel(stream, filename, python_cp, *, check_platform):
    """Map wheel root and .data/{purelib,platlib} to importable unpacked files."""
    with ZipFile(stream) as archive:
        tree = Tree(archive)
        meta, = [p for p in tree.files if re.fullmatch(r'[^/]+\.dist-info/METADATA', p)]
        dist, version = metadata(tree, meta)
        parts = filename.removesuffix('.whl').split('-')
        require(len(parts) in (5, 6) and (normalize(parts[0]), parts[1]) == (dist, version),
                f'wheel filename/metadata mismatch {filename}')
        prefix = meta.split('/')[0].removesuffix('.dist-info')
        require(prefix == '-'.join(parts[:2]) and prefix + '.dist-info/WHEEL' in tree.files,
                f'invalid wheel metadata directory in {filename}')
        tags = expanded_tag('-'.join(parts[-3:]))
        with tree.open(prefix + '.dist-info/WHEEL') as stream:
            claims = BytesParser().parse(stream, headersonly=True).get_all('Tag', [])
        require(tags == {item for tag in claims for item in expanded_tag(tag)}, f'wheel tag mismatch {filename}')
        candidates = [platform for p, b, platform in tags if compatible_python(p, b, python_cp)]
        require(candidates, f'wheel incompatible with {python_cp}: {filename}')
        if check_platform:
            require(any(map(compatible_platform, candidates)), f'wheel platform mismatch: {filename}')
        layout = {}
        for src in sorted(tree.files):
            target = src
            if src.startswith(prefix + '.data/'):
                _, scheme, target = src.split('/', 2)
                if scheme in ('scripts', 'headers', 'data'):
                    continue  # PYTHONPATH overlays contain importable resources only.
                require(scheme in ('purelib', 'platlib'), f'unknown wheel installation scheme {scheme}')
            check_native_name(target, python_cp, check_platform)
            layout[src] = install_path(target)
            if shared_object(target):
                with tree.open(src) as stream:
                    check_elf(target, stream.read(64))
        return dist, version, layout


def lock_pins(lock):
    if lock is None:
        return None, None
    data = lock.read_bytes()
    pins = {(normalize(p['name']), p['version']) for p in tomllib.loads(data.decode())['package']}
    return pins, sha(data)


def check_pin(pins, name, version):
    require(pins is None or (name, version) in pins, f'{name} {version} absent from uv.lock')


def inputs(source, pins, python_cp):
    wheels = sorted(source.glob('*.whl'))
    if wheels:
        require(not list(source.glob('*.dist-info')), 'mixed wheelhouse and site-packages')
        for path in wheels:
            if base(path.name.split('-')[0]):
                continue
            require(path.is_file() and not path.is_symlink(), f'invalid wheel {path}')
            yield 'wheels/' + path.name, path
        return
    included = set()
    for info in sorted(source.glob('*.dist-info')):
        require(not info.is_symlink(), f'symlink distribution {info}')
        if base(info.name.split('-')[0]):
            continue
        for leaf in ('METADATA', 'RECORD'):
            require((info / leaf).is_file() and not (info / leaf).is_symlink(), f'missing or linked {info / leaf}')
        with (info / 'METADATA').open('rb') as stream:
            meta = BytesParser().parse(stream, headersonly=True)
        name, version = normalize(meta['Name']), meta['Version']
        stem, info_version = info.name.removesuffix('.dist-info').rsplit('-', 1)
        require(normalize(stem) == name and info_version == version,
                f'inconsistent distribution metadata {info}')
        if base(name):
            continue
        check_pin(pins, name, version)
        with (info / 'RECORD').open(newline='') as record:
            paths = set()
            for number, row in enumerate(csv.reader(record, strict=True), 1):
                require(len(row) == 3 and row[0], f'malformed {info.name}/RECORD row {number}')
                paths.add(row[0])
        require({info.name + '/METADATA', info.name + '/RECORD'} <= paths, f'incomplete RECORD {info}')
        for rel in sorted(paths):
            if re.fullmatch(r'(?:\.\./)+bin/[\w.-]+', rel) or '__pycache__' in rel.split('/') or rel.endswith('.pyc'):
                continue
            install_path(rel)
            check_native_name(rel, python_cp, False)
            path = source / rel
            require(path.resolve() == path and path.is_file(), f'missing or linked file {rel}')
            if rel not in included:
                included.add(rel)
                yield 'site/' + rel, path


def manifest_for(host, entries, lock_sha):
    data = dict(schema_version=SCHEMA, abi_tag=asdict(host), entries=entries, uv_lock_sha256=lock_sha)
    return {**data, 'overlay_sha256': sha(json_bytes(data))}


def pack(args, host):
    source = args.source_dir.resolve(strict=True)
    out = args.out.parent.resolve(strict=True) / args.out.name
    require(not out.exists() and not out.is_symlink() and not out.is_relative_to(source),
            'output must be a fresh path outside source')
    pins, lock_sha = lock_pins(args.uv_lock)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.overlay-pack-') as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        entries = []
        installed = set()
        for rel, path in sorted(inputs(source, pins, host.python_cp)):
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open('rb') as stream, target.open('xb') as dest:
                entries.append(dict(relpath=rel, **digest_file(stream, dest, rel)))
            if rel.startswith('wheels/'):
                with target.open('rb') as stream:
                    name, version, layout = wheel(stream, path.name, host.python_cp, check_platform=False)
                check_pin(pins, name, version)
                require(not installed.intersection(layout.values()), f'overlapping distribution {name}')
                installed.update(layout.values())
        require(entries, 'no non-base distributions found')
        manifest = manifest_for(host, entries, lock_sha)
        (stage / MANIFEST).write_bytes(json_bytes(manifest))
        if out.suffix == '.zip':
            archive = Path(tmp) / 'bundle.zip'
            with ZipFile(archive, 'w') as z:
                for path in sorted(stage.rglob('*')):
                    if path.is_file():
                        info = ZipInfo(path.relative_to(stage).as_posix())
                        info.file_size = path.stat().st_size
                        with path.open('rb') as src, z.open(info, 'w') as dst:
                            shutil.copyfileobj(src, dst, 1024 * 1024)
            stage = archive
        atomic_rename(stage, out, exchange=False)
    receipt = dict(action='packed_overlay', overlay_sha256=manifest['overlay_sha256'])
    if args.exclude_base_torch:
        receipt['base_torch_excluded'] = True
    return receipt


def checked_file(entry, stream, out=None):
    rel = entry['relpath']
    require(entry == dict(relpath=rel, **digest_file(stream, out, rel)), f'SHA-256/size mismatch {rel}')


def validated(tree, host):
    with tree.open(MANIFEST) as stream:
        data = json.load(stream)
    require(data['schema_version'] == SCHEMA, 'invalid bundle schema')
    tag = AbiTag(**data['abi_tag'])
    tag.check(host)
    entries = data['entries']
    require(type(entries) is list, 'entries must be a list')
    for entry in entries:
        require(type(entry) is dict and set(entry) == {'relpath', 'size_bytes', 'sha256'} and
                type(entry['size_bytes']) is int and entry['size_bytes'] >= 0 and
                isinstance(entry['sha256'], str) and re.fullmatch('[0-9a-f]{64}', entry['sha256']),
                'invalid manifest entry')
    lock = data['uv_lock_sha256']
    require(lock is None or re.fullmatch('[0-9a-f]{64}', lock), 'invalid lock digest')
    require(data == manifest_for(tag, entries, lock), 'manifest SHA-256 mismatch')
    names = [safe_path(item['relpath']) for item in entries]
    require(names and names == sorted(set(names)) and tree.files == {*names, MANIFEST},
            'bundle inventory mismatch')
    layout = {}
    for entry in entries:
        rel = entry['relpath']
        with tree.open(rel) as stream:
            checked_file(entry, stream)
            prefix, path = rel.split('/', 1)
            if prefix == 'site':
                check_native_name(path, host.python_cp, True)
                targets = {None: install_path(path)}
            else:
                require(prefix == 'wheels' and '/' not in path and path.endswith('.whl') and
                        not base(path.split('-')[0]), f'unexpected payload {rel}')
                stream.seek(0)
                _, _, targets = wheel(stream, path, host.python_cp, check_platform=True)
            for member, target in targets.items():
                require(target not in layout, f'overlapping distributions at {target}')
                layout[target] = (rel, member)
    for path in layout:
        require(not any(str(parent) in layout for parent in Path(path).parents), f'conflicting target {path}')
    return data, layout


def materialize(tree, entries, layout, stage):
    by_source = {}
    for target, (rel, member) in layout.items():
        by_source.setdefault(rel, []).append((member, target))
    for entry in entries:
        rel = entry['relpath']
        members = by_source[rel]
        with ExitStack() as stack:
            stream = stack.enter_context(tree.open(rel))
            archive = None
            if members[0][0] is not None:
                # Install only the verified bytes, even if the source wheel is concurrently replaced.
                snapshot = stack.enter_context(tempfile.TemporaryFile(dir=stage.parent))
                checked_file(entry, stream, snapshot)
                archive = stack.enter_context(ZipFile(snapshot))
            for member, name in members:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as out:
                    if archive is None:
                        checked_file(entry, stream, out)
                    else:
                        with archive.open(member) as src:
                            shutil.copyfileobj(src, out, 1024 * 1024)


def no_network(event, args):
    if event.startswith('socket.'):
        raise RuntimeError(f'offline overlay rejected {event}')


def verify_imports(root, layout):
    modules = set()
    for path in layout:
        parts = path.split('/')
        if len(parts) == 1 and path.endswith(('.py', '.so')):
            modules.add(parts[0].split('.')[0])
        if len(parts) > 1 and parts[0].isidentifier() and path.endswith(('.py', '.so')):
            modules.add(parts[0])
    if modules:
        code = """
import importlib, sys
from pathlib import Path
def offline(event, args):
    if event.startswith('socket.'):
        raise RuntimeError('offline import rejected ' + event)
sys.addaudithook(offline)
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
for name in sys.argv[2:]:
    module = importlib.import_module(name)
    paths = getattr(module, '__path__', ()) or [module.__file__]
    if not any(Path(path).resolve().is_relative_to(root) for path in paths):
        raise ValueError(f'{name} did not import from {root}')
"""
        subprocess.run([sys.executable, '-I', '-B', '-c', code, root, *sorted(modules)],
                       check=True, stdout=sys.stderr)


def atomic_rename(stage, dest, *, exchange):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(dest), 2 if exchange else 1):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), dest)


def restore(args, host, tree, manifest, layout):
    import fcntl
    dest = args.dest_dir.absolute()
    require(not dest.is_symlink() and dest.resolve() == dest, 'refusing symlink destination')
    require(not args.bundle.resolve().is_relative_to(dest) and
            not dest.is_relative_to(args.bundle.resolve()), 'destination overlaps bundle')
    stamp = dict(overlay_sha256=manifest['overlay_sha256'], host_abi_tag=asdict(host), files=sorted(layout))
    # Serialize publishers on an existing parent inode without creating lock files.
    fd = os.open(dest.parent, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        prior = dest.stat() if dest.exists() else None
        if prior:
            require(dest.is_dir() and not dest.is_symlink(), 'destination is not a directory')
            require((dest / STAMP).is_file() or not any(dest.iterdir()), 'refusing to replace an unrelated directory')
            inventory = {p for p in Tree(dest).files if not ('__pycache__' in p.split('/') and p.endswith('.pyc'))}
            if inventory:
                require(STAMP in inventory, 'refusing to replace an unrelated directory')
                old = json.loads((dest / STAMP).read_bytes())
                AbiTag(**old['host_abi_tag'])
                require(re.fullmatch('[0-9a-f]{64}', old['overlay_sha256']) and
                        inventory <= {STAMP, *(install_path(p) for p in old['files'])}, 'foreign overlay contents')
                if old == stamp and inventory == {STAMP, *layout}:
                    if args.verify_imports:
                        verify_imports(dest, layout)
                    return 'reused_cached_overlay'
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.overlay-stage-') as tmp:
            stage = Path(tmp) / 'site'
            stage.mkdir()
            materialize(tree, manifest['entries'], layout, stage)
            if args.verify_imports:
                verify_imports(stage, layout)
            (stage / STAMP).write_bytes(json_bytes(stamp))
            if prior:
                require(os.path.samestat(prior, dest.stat()), 'overlay destination changed during restore')
            atomic_rename(stage, dest, exchange=prior is not None)
        return 'restored_overlay'
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('pack', 'verify', 'restore'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--abi-tag' if name == 'pack' else '--expected-abi-json', dest='abi_json',
                         help='ABI object as literal JSON or a JSON file')
        cmd.add_argument('--allow-no-torch', action='store_true')
        if name == 'pack':
            cmd.add_argument('--sm-arch')
            cmd.add_argument('--exclude-base-torch', action='store_true',
                             help='affirm base distribution exclusion in the pack receipt (always enforced)')
            cmd.add_argument('--source-dir', required=True, type=Path)
            cmd.add_argument('--out', required=True, type=Path, help='fresh directory or .zip path')
            cmd.add_argument('--uv-lock', type=Path)
        else:
            cmd.set_defaults(sm_arch=None)
            cmd.add_argument('--bundle', required=True, type=Path)
        if name == 'restore':
            cmd.add_argument('--dest-dir', required=True, type=Path, help='isolated PYTHONPATH directory')
            cmd.add_argument('--verify-imports', action='store_true')
    args = parser.parse_args()
    os.environ.update(PIP_NO_INDEX='1', UV_OFFLINE='1')
    sys.addaudithook(no_network)
    host = abi(args)
    if args.command == 'pack':
        result = pack(args, host)
    else:
        with ExitStack() as stack:
            bundle = args.bundle if args.bundle.is_dir() else stack.enter_context(ZipFile(args.bundle))
            tree = Tree(bundle)
            manifest, layout = validated(tree, host)
            action = restore(args, host, tree, manifest, layout) if args.command == 'restore' else 'verified_overlay'
            result = dict(action=action, overlay_sha256=manifest['overlay_sha256'])
    print(json.dumps(dict(status='ok', **result), sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TypeError, OSError, KeyError, ImportError, RuntimeError, BadZipFile, csv.Error, subprocess.CalledProcessError) as exc:
        sys.exit(f'overlay: {exc}')
