"""Check the Windows freeze, launcher and per-user project association."""

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


RECIPE = Path(__file__).resolve().parents[2] / "packaging/windows"


class WindowsFreezeTests(unittest.TestCase):
    def test_qt_runtime_matches_the_interpreter(self):
        freeze = runpy.run_path(str(RECIPE / "freeze.py"))
        wanted = freeze["wanted_dependency"]
        for name in ("sip.cp312-win_amd64.pyd", "QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd",
                     "QtSvg.pyd", "Qt6/bin/Qt6Core.dll", "Qt6/plugins/platforms/qwindows.dll"):
            self.assertTrue(wanted(Path("PyQt6") / name), name)
        self.assertFalse(wanted(Path("PyQt6/sip.cp311-win_amd64.pyd")))
        self.assertEqual(freeze["PYTHON_DLL"], "python312")

    def test_imagecodecs_runtime_files_survive_filter(self):
        freeze = runpy.run_path(str(RECIPE / "freeze.py"))
        wanted = freeze["wanted_dependency"]
        for relative in (
            "imagecodecs/__init__.py",
            "imagecodecs/_shared.cp312-win_amd64.pyd",
            "imagecodecs/_imcd.cp312-win_amd64.pyd",
            "imagecodecs/_cms.cp312-win_amd64.pyd",
            "imagecodecs/codec.dll",
            "imagecodecs.libs/codec.dll",
            "imagecodecs.libs/.load-order-imagecodecs",
        ):
            with self.subTest(relative=relative):
                self.assertTrue(wanted(Path(relative)))
        self.assertFalse(wanted(Path("../../Scripts/imagecodecs.exe")))

    @unittest.skipUnless(os.name == "nt", "requires the .NET Framework C# compiler")
    def test_launcher_forwards_project_from_explorer_and_command_line(self):
        csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        if not csc.is_file():
            self.skipTest("requires the .NET Framework C# compiler")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            install = root / "installed app"
            runtime = install / "runtime"
            runtime.mkdir(parents=True)
            exe = install / "MeteorCraft.exe"
            subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/warnaserror",
                            "/reference:System.Windows.Forms.dll", f"/out:{exe}", RECIPE / "Launcher.cs"],
                           check=True)
            # Capture the child process' actual argv, including Windows quoting.
            stub = root / "CaptureArgs.cs"
            stub.write_text('class Capture { static void Main(string[] args) { '
                            'System.IO.File.WriteAllLines("argv.txt", args); } }', encoding="ascii")
            subprocess.run([csc, "/nologo", f"/out:{runtime / 'python.exe'}", stub], check=True)
            project = root / "夏季 panorama.mcproj"
            project.touch()
            for args in ([], [project.name], ["--project", str(project)]):
                with self.subTest(args=args):
                    subprocess.run([exe, *args], cwd=root, check=True, timeout=15)
                    captured = (install / "argv.txt").read_text("utf-8-sig").splitlines()
                    expected = ["-I", "-B", str(install / "launch.py")]
                    if args:
                        expected.extend(["--project", str(project)])
                    self.assertEqual(captured, expected)

    @unittest.skipUnless(os.name == "nt" and sys.maxsize > 2**32, "requires x64 Windows Installer")
    def test_msi_registers_project_association_per_user(self):
        import msilib
        from PIL import Image

        recipe = runpy.run_path(str(RECIPE / "make_msi.py"))
        version = runpy.run_path(str(RECIPE / "freeze.py"))["VERSION"]
        from meteorcraft_ui import __version__
        self.assertEqual(version, __version__)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            freeze = root / "freeze"
            exe = freeze / "payload/MeteorCraft.exe"
            icon = freeze / "recipe/MeteorCraft.ico"
            exe.parent.mkdir(parents=True)
            icon.parent.mkdir()
            shutil.copyfile(sys.executable, exe)
            app = freeze / "payload/src/meteorcraft_ui/__init__.py"
            app.parent.mkdir(parents=True)
            app.write_text(f'__version__ = "{version}"\n', encoding="utf8")
            Image.new("RGB", (16, 16)).save(icon)
            manifest = {"version": version, "files": {
                path.relative_to(freeze).as_posix(): recipe["digest"](path) for path in (exe, icon, app)}}
            (freeze / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            output = root / "sample.msi"
            recipe["build"](freeze, output)
            db = msilib.OpenDatabase(str(output), msilib.MSIDBOPEN_READONLY)
            try:
                view = db.OpenView("SELECT `Root`, `Key`, `Name`, `Value`, `Component_` FROM `Registry`")
                view.Execute(None)
                entries = {}
                while (row := view.Fetch()) is not None:
                    self.assertEqual(row.GetInteger(1), 1)  # HKCU
                    self.assertEqual(row.GetString(3), "")  # Default value
                    self.assertEqual(row.GetString(5), "ProjectAssociation")
                    entries[row.GetString(2)] = row.GetString(4)
                view.Close()
                del view  # Release the Windows Installer handle before removing the MSI.
                prog_id = r"Software\Classes\MeteorCraft.Project"
                self.assertEqual(entries, {
                    r"Software\Classes\.mcproj": "MeteorCraft.Project",
                    prog_id: "MeteorCraft Project",
                    prog_id + r"\DefaultIcon": "[INSTALLDIR]MeteorCraft.exe,0",
                    prog_id + r"\shell\open\command": '"[INSTALLDIR]MeteorCraft.exe" "%1"',
                })
            finally:
                db.Close()
