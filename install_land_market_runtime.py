"""Install the optional PATH land-market initializer for this project and platform."""
import platform
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

if __name__ == '__main__':
    system = platform.system()
    machine = platform.machine().lower()
    libraries = {
        ('Darwin', 'arm64'): ('libpath50.silicon.dylib', 'liblusol.silicon.dylib'),
        ('Darwin', 'x86_64'): ('libpath50.dylib', 'liblusol.dylib'),
        ('Linux', 'x86_64'): ('libpath50.so', 'liblusol.so'),
        ('Windows', 'amd64'): ('path50.dll', 'lusol.dll')
    }
    if (system, machine) not in libraries:
        raise SystemExit(f'No published PATH binary configured for {system}/{machine}')
    destination = Path(__file__).resolve().parent / '.seeds_runtime' / f'{system}-{machine}'
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--upgrade',
                    '--target', str(destination / 'python'), 'path-capi-python==0.1.0'], check=True)
    source = 'https://pages.cs.wisc.edu/~ferris/path/'
    paths = {}
    for key, name in zip(('path', 'lusol'), libraries[system, machine]):
        with urlopen(source + 'julia/' + name, timeout=45) as response:
            (destination / name).write_bytes(response.read())
        paths[key] = name
    with urlopen(source + 'LICENSE', timeout=45) as response:
        (destination / 'LICENSE').write_bytes(response.read())
    import json
    (destination / 'libraries.json').write_text(json.dumps(paths, indent=2))
    print(f'Installed PATH land-market initializer in {destination}')
