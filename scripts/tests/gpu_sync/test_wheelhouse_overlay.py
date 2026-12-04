import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
import gpu_wheelhouse_overlay as overlay


class OverlayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'wheels'
        self.source.mkdir()
        self.bundle = self.root / 'bundle'
        self.dest = self.root / 'overlay'
        self.shim = self.root / 'runtime'
        self.shim.mkdir()
        (self.shim / 'torch.py').write_text(
            "from types import SimpleNamespace\n__version__ = '2.6.1+cu124'\n"
            "version = SimpleNamespace(cuda='12.4')\n"
            "cuda = SimpleNamespace(get_device_capability=lambda device: (9, 0))\n")
        cp = f'cp{sys.version_info.major}{sys.version_info.minor}'
        self.abi = dict(python_cp=cp, torch_mm='2.6', cuda_mm='12.4', sm_arch='sm_90')

    def wheel(self, name='worker', files=None, tag='py3-none-any'):
        metadata = f'{name}-1.0.dist-info'
        path = self.source / f'{name}-1.0-{tag}.whl'
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr(metadata + '/METADATA', f'Name: {name}\nVersion: 1.0\n')
            z.writestr(metadata + '/WHEEL', f'Wheel-Version: 1.0\nTag: {tag}\n')
            for key, value in (files or {name + '.py': 'value = 41'}).items():
                z.writestr(key, value)
        return path

    def cli(self, command, *arguments, abi=None, ok=True):
        args = ['--source-dir', self.source, '--out', self.bundle] if command == 'pack' else ['--bundle', self.bundle]
        if command == 'restore':
            args += ['--dest-dir', self.dest]
        result = subprocess.run(
            [sys.executable, SCRIPTS / 'gpu_wheelhouse_overlay.py', command, *args,
             '--abi-tag' if command == 'pack' else '--expected-abi-json', json.dumps(abi or self.abi), *arguments],
            capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(self.shim), 'PYTHONDONTWRITEBYTECODE': '1'})
        if not ok:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_roundtrip_and_stamp(self):
        self.wheel()
        self.wheel('torch')
        self.wheel('nvidia_demo')
        self.wheel('triton')
        self.wheel('cuda_demo')
        lock = self.root / 'uv.lock'
        lock.write_text('[[package]]\nname="worker"\nversion="1.0"\n')
        receipt = self.cli('pack', '--uv-lock', lock, '--exclude-base-torch')
        self.assertTrue(receipt['base_torch_excluded'])
        key = receipt['overlay_sha256']
        self.assertEqual(self.cli('verify')['overlay_sha256'], key)
        self.assertEqual(self.cli('restore', '--verify-imports')['action'], 'restored_overlay')
        self.assertTrue((self.dest / 'worker.py').is_file())
        for name in ('torch', 'triton', 'nvidia_demo', 'cuda_demo'):
            self.assertFalse((self.dest / (name + '.py')).exists())
        installed = self.dest / 'worker.py'
        inode = installed.stat().st_ino
        self.assertEqual(self.cli('restore')['action'], 'reused_cached_overlay')
        self.assertEqual(installed.stat().st_ino, inode)
        payload, = self.bundle.rglob('*.whl')
        with payload.open('ab') as stream:
            stream.write(b'changed')
        self.assertIn('SHA-256', self.cli('restore', ok=False))
        self.assertEqual(installed.stat().st_ino, inode)

    def test_axes_and_content_fail_closed(self):
        self.wheel()
        self.cli('pack')
        self.dest.mkdir()
        sentinel = self.dest / 'keep'
        sentinel.write_bytes(b'preserved')
        for axis, other in dict(python_cp='cp310' if self.abi['python_cp'] != 'cp310' else 'cp311', torch_mm='2.5', cuda_mm='12.1', sm_arch='sm_80').items():
            with self.subTest(axis=axis):
                for cmd in ('verify', 'restore'):
                    self.assertIn(axis, self.cli(cmd, abi={**self.abi, axis: other}, ok=False))
        payload, = self.bundle.rglob('*.whl')
        with payload.open('r+b') as stream:
            stream.write(b'!!')
        self.assertIn('SHA-256', self.cli('restore', ok=False))
        self.assertEqual(list(self.dest.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b'preserved')

    def test_zip_and_any_sm_lock_consistency(self):
        self.wheel()
        self.bundle = self.root / 'first.zip'
        lock = self.root / 'uv.lock'
        lock.write_text('[[package]]\nname="worker"\nversion="2.0"\n')
        self.assertIn('uv.lock', self.cli('pack', '--uv-lock', lock, ok=False))
        self.assertFalse(self.bundle.exists())
        any_sm = {**self.abi, 'sm_arch': 'any'}
        first = self.cli('pack', abi=any_sm)
        original = self.bundle.read_bytes()
        self.bundle = self.root / 'second.zip'
        self.assertEqual(first, self.cli('pack', abi=any_sm))
        self.assertEqual(original, self.bundle.read_bytes())
        self.cli('restore')
        self.assertIn('cuda_mm', self.cli('verify', abi={**self.abi, 'cuda_mm': 'cpu'}, ok=False))

    def test_malformed_inventory_and_forbidden_wheel_members(self):
        for name in ('../escape', '/abs', 'nested/../escape', 'torch/__init__.py', 'nvidia/cuda.so',
                     'worker-1.0.data/platlib/torch.py', 'x.pth'):
            with self.subTest(name=name):
                self.wheel(files={name: 'x'})
                self.cli('pack', ok=False)
                self.assertFalse(self.bundle.exists())
        self.wheel()
        self.cli('pack')
        self.cli('restore')
        before = (self.dest / overlay.STAMP).read_bytes()
        path = self.bundle / overlay.MANIFEST
        original = json.loads(path.read_bytes())
        for name in ('site/../escape', '/escape', 'site/torch/foo'):
            data = {**original, 'entries': [dict(original['entries'][0], relpath=name)]}
            del data['overlay_sha256']
            data['overlay_sha256'] = overlay.sha(overlay.json_bytes(data))
            path.write_bytes(overlay.json_bytes(data))
            self.cli('restore', ok=False)
            self.assertEqual((self.dest / overlay.STAMP).read_bytes(), before)
            self.assertFalse((self.root / 'escape').exists())

    def test_installed_site_ownership_and_fresh_replacement(self):
        def dist(name, version, files):
            info = self.source / f'{name}-{version}.dist-info'
            info.mkdir()
            (info / 'METADATA').write_text(f'Name: {name}\nVersion: {version}\n')
            for rel, data in files.items():
                dest = self.source / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(data)
            record = [*files, info.name + '/METADATA', info.name + '/RECORD']
            (info / 'RECORD').write_text(''.join(rel + ',,\n' for rel in record))
        dist('worker', '1.0', {'worker/__init__.py': 'value = 1'})
        dist('torch', '2.6', {'torch/__init__.py': 'raise ValueError()'})
        self.cli('pack')
        self.cli('restore', '--verify-imports')
        self.assertFalse((self.dest / 'torch').exists())
        file = self.source / 'worker/__init__.py'
        file.write_text('value = 2')
        self.bundle = self.root / 'new'
        self.cli('pack')
        self.assertEqual(self.cli('restore')['action'], 'restored_overlay')
        self.assertEqual((self.dest / 'worker/__init__.py').read_text(), 'value = 2')
        (self.dest / 'worker/__init__.py').unlink()
        self.assertEqual(self.cli('restore')['action'], 'restored_overlay')
        self.bundle = self.root / 'bad'
        with (self.source / 'worker-1.0.dist-info/RECORD').open('a') as stream:
            stream.write('../outside,,\n')
        self.assertIn('invalid path', self.cli('pack', ok=False))

    def test_native_platlib_and_offline_imports(self):
        import _csv
        native = Path(_csv.__file__)
        probe = """
import os, socket
assert os.environ['PIP_NO_INDEX'] == '1'
assert os.environ['UV_OFFLINE'] == '1'
try:
    socket.socket()
except RuntimeError as error:
    assert 'offline' in str(error)
else:
    raise AssertionError('socket created')
"""
        cp = f'cp{sys.version_info.major}{sys.version_info.minor}'
        self.abi['python_cp'] = cp
        self.wheel(files={'worker-1.0.data/platlib/' + native.name: native.read_bytes(),
                          'worker.py': probe}, tag=f'{cp}-{cp}-linux_x86_64')
        self.cli('pack')
        self.cli('restore', '--verify-imports')
        self.assertEqual((self.dest / native.name).read_bytes(), native.read_bytes())

    def test_import_failure_preserves_active_overlay(self):
        self.wheel()
        self.cli('pack')
        self.cli('restore')
        stamp = (self.dest / overlay.STAMP).read_bytes()
        self.bundle = self.root / 'more'
        self.wheel(files={'worker.py': 'raise RuntimeError("invalid distribution")'})
        self.cli('pack')
        self.assertIn('invalid distribution', self.cli('restore', '--verify-imports', ok=False))
        self.assertEqual((self.dest / overlay.STAMP).read_bytes(), stamp)
        self.assertEqual((self.dest / 'worker.py').read_text(), 'value = 41')

    def test_wheel_python_tags_and_extension_filenames(self):
        self.abi['python_cp'] = 'cp311'
        for tag in ('cp310-cp310-linux_x86_64', 'cp312-abi3-linux_x86_64', 'pp311-pypy311-linux_x86_64'):
            with self.subTest(tag=tag):
                path = self.wheel(tag=tag)
                self.assertIn('incompatible with cp311', self.cli('pack', ok=False))
                path.unlink()
        path = self.wheel(files={'bad.cpython-312-x86_64-linux-gnu.so': b'bad'})
        self.assertIn('extension incompatible', self.cli('pack', ok=False))
        path.unlink()
        path = self.wheel(tag='cp310-abi3-linux_x86_64')
        self.cli('pack')
        self.cli('verify')
        manifest = self.bundle / overlay.MANIFEST
        data = json.loads(manifest.read_bytes())
        older = {**self.abi, 'python_cp': 'cp39'}
        data.update(abi_tag=older)
        del data['overlay_sha256']
        data['overlay_sha256'] = overlay.sha(overlay.json_bytes(data))
        manifest.write_bytes(overlay.json_bytes(data))
        self.assertIn('incompatible with cp39', self.cli('verify', abi=older, ok=False))
        path.unlink()
        self.bundle = self.root / 'compressed'
        self.wheel(tag='py2.py3-none-any')
        self.cli('pack')
        self.cli('verify')

    def test_restore_binds_actual_host_and_native_platform(self):
        self.wheel()
        asserted = {**self.abi, 'sm_arch': 'sm_80'}
        self.cli('pack', abi=asserted)
        self.cli('verify', abi=asserted)
        self.assertIn('sm_arch', self.cli('restore', abi=asserted, ok=False))
        self.assertFalse(self.dest.exists())
        for path in self.source.glob('*.whl'):
            path.unlink()
        import _csv
        for name, tag, files in [
            ('wrong_os', 'py3-none-win_amd64', {'worker.py': ''}),
            ('wrong_cpu', 'py3-none-linux_s390x', {'worker.py': ''}),
            ('bad_extension', 'py3-none-any',
             {f"mod.cpython-{self.abi['python_cp'][2:]}-nonexistent-linux-gnu.so": Path(_csv.__file__).read_bytes()}),
        ]:
            with self.subTest(name=name):
                self.bundle = self.root / name
                path = self.wheel(files=files, tag=tag)
                self.cli('pack')
                self.assertIn('platform mismatch', self.cli('verify', ok=False))
                self.assertIn('platform mismatch', self.cli('restore', ok=False))
                self.assertFalse(self.dest.exists())
                path.unlink()

    def test_manifest_size_type_record_and_pack_destination(self):
        self.wheel()
        self.cli('pack')
        path = self.bundle / overlay.MANIFEST
        original = json.loads(path.read_bytes())
        for value in (True, float(original['entries'][0]['size_bytes'])):
            data = {**original, 'entries': [dict(original['entries'][0], size_bytes=value)]}
            del data['overlay_sha256']
            data['overlay_sha256'] = overlay.sha(overlay.json_bytes(data))
            path.write_bytes(overlay.json_bytes(data))
            self.assertIn('invalid manifest entry', self.cli('restore', ok=False))
            self.assertFalse(self.dest.exists())
        link = self.root / 'alias'
        link.symlink_to(self.source, target_is_directory=True)
        self.bundle = link / 'nested'
        self.assertIn('outside source', self.cli('pack', ok=False))
        self.assertFalse(self.bundle.exists())
        with self.assertRaises(FileExistsError):
            overlay.atomic_rename(path, self.bundle.parent, exchange=False)
        self.assertTrue(path.exists())
        for wheel in self.source.glob('*.whl'):
            wheel.unlink()
        info = self.source / 'worker-1.0.dist-info'
        info.mkdir()
        (info / 'METADATA').write_text('Name: worker\nVersion: 1.0\n')
        self.bundle = self.root / 'invalid'
        for row in ('\n', 'worker.py,,extra,trailing\n'):
            (info / 'RECORD').write_text(row)
            self.assertIn('RECORD row 1', self.cli('pack', ok=False))

    def test_native_elf_header_validated_for_untagged_and_abi3_members(self):
        import _csv
        original = Path(_csv.__file__).read_bytes()
        name = '_csv.abi3.so'
        (self.source / name).write_bytes(original)
        info = self.source / 'worker-1.0.dist-info'
        info.mkdir()
        (info / 'METADATA').write_text('Name: worker\nVersion: 1.0\n')
        (info / 'RECORD').write_text(f'{name},,\n{info.name}/METADATA,,\n{info.name}/RECORD,,\n')
        self.cli('pack')
        self.cli('restore', '--verify-imports')
        installed = self.dest / name
        saved_inode = installed.stat().st_ino
        manifest = self.bundle / overlay.MANIFEST
        for offset, replacement in [(18, b'\xff\xff'), (4, b'\x01' if original[4] == 2 else b'\x02'),
                                    (5, b'\xff'), (7, b'\x09'), (0, b'MZ')]:
            with self.subTest(offset=offset):
                incompatible = bytearray(original)
                incompatible[offset:offset + len(replacement)] = replacement
                payload = self.bundle / 'site' / name
                payload.write_bytes(incompatible)
                data = json.loads(manifest.read_bytes())
                entry, = [e for e in data['entries'] if e['relpath'] == 'site/' + name]
                entry['sha256'] = overlay.sha(incompatible)
                del data['overlay_sha256']
                data['overlay_sha256'] = overlay.sha(overlay.json_bytes(data))
                manifest.write_bytes(overlay.json_bytes(data))
                for cmd in ('verify', 'restore'):
                    self.assertIn('ELF platform mismatch', self.cli(cmd, ok=False))
                self.assertEqual(installed.stat().st_ino, saved_inode)
                self.assertEqual(installed.read_bytes(), original)
        self.source = self.root / 'bad-wheels'
        self.source.mkdir()
        self.bundle = self.root / 'failed-pack'
        self.wheel(files={'_csv.so': incompatible})
        self.assertIn('ELF platform mismatch', self.cli('pack', ok=False))
        self.assertFalse(self.bundle.exists())
