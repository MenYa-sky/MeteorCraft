"""Separate bundled resources from writable jobs; dispatch only bundled workers."""
from .i18n import tr
from pathlib import Path
import os
import sys

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
WORKERS = frozenset(('assist_local_intake.py', 'check_meteor_coverage.py',
                     'meteorcraft_meteor_job.py', 'meteorcraft_export_job.py'))


def data_root():
    from .storage import task_root
    return task_root()


def worker_command(arguments):
    arguments = list(arguments)
    if arguments and arguments[0] == '-u':
        arguments.pop(0)
    name = Path(arguments.pop(0)).name
    if name not in WORKERS:
        raise ValueError(tr('未知后台任务：') + name)
    script = BUNDLE_ROOT / 'scripts' / name
    if getattr(sys, 'frozen', False):
        return sys.executable, ['--worker', name, *arguments]
    return sys.executable, ['-u', str(script), *arguments]


def configure_qt():
    if getattr(sys, 'frozen', False):
        plugins = BUNDLE_ROOT / 'PyQt5/Qt5/plugins'
    else:
        plugins = Path(sys.prefix) / 'Lib/site-packages/PyQt5/Qt5/plugins'
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(plugins / 'platforms')
    os.environ.pop('QT_PLUGIN_PATH', None)

