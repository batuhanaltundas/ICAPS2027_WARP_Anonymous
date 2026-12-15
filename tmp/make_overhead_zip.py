"""Package portable code without copying or deleting measured results."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
names = ('replay_schedule_overhead.py', 'run_overhead_remote.sh',
         'run_overhead_640.sh', 'test_replay_schedule_overhead.py',
         'test_live_overhead.py', 'overhead_analysis_README.md', 'make_overhead_zip.py')
paths = tuple(f'tmp/{name}' for name in names) + (
    'evaluation/evaluate_warmstart.py', 'solvers/milp_solver.py')
archive = root / 'tmp.zip'
temporary = root / 'tmp.zip.partial'
with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as package:
    for relative in paths:
        package.write(root / relative, arcname=relative)
with ZipFile(temporary) as package:
    assert package.testzip() is None
    assert set(package.namelist()) == set(paths)
temporary.replace(archive)
print(f'{archive} ({archive.stat().st_size:,} bytes; code and instructions only)')
