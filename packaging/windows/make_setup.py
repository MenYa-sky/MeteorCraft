"""Build the standalone Windows wizard around a verified MeteorCraft MSI."""

import argparse
import json
import msilib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

from freeze import write_launcher_assembly_info
from make_msi import build as build_msi, digest, guid


def build(freeze, output, msi=None):
    if output.exists() or output.suffix.lower() != ".exe":
        raise ValueError("Use a new .exe output path")
    manifest = json.loads((freeze / "manifest.json").read_text("utf8"))
    version = manifest["version"]
    label = f"{version}-rc{manifest['rc']}" if manifest.get("rc") else version
    recipe = Path(__file__).resolve().parent
    icon = freeze / "recipe/MeteorCraft.ico"
    if digest(icon) != manifest["files"]["recipe/MeteorCraft.ico"]:
        raise ValueError("The frozen installer icon has changed")
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".setup-") as scratch:
        scratch = Path(scratch)
        bundled = scratch / "MeteorCraft.msi"
        if msi is None:
            build_msi(freeze, bundled)
        else:
            # Build from a private snapshot of the existing package.
            shutil.copyfile(msi, bundled)
        db = msilib.OpenDatabase(str(bundled), msilib.MSIDBOPEN_READONLY)
        try:
            view = db.OpenView("SELECT `Property`, `Value` FROM `Property`")
            view.Execute(None)
            properties = {}
            while (row := view.Fetch()) is not None:
                properties[row.GetString(1)] = row.GetString(2)
            view.Close()
            del view
        finally:
            db.Close()
        if (properties.get("ProductVersion"), properties.get("ProductCode"), properties.get("UpgradeCode")) != (
            version, guid(label), guid("family")
        ):
            raise ValueError("The MSI does not match the frozen MeteorCraft product and version")
        info = write_launcher_assembly_info(scratch, version, label)
        identity = scratch / "SetupProduct.cs"
        identity.write_text(
            'internal static class SetupProduct {\n'
            f'    internal const string Code = "{properties["ProductCode"]}";\n'
            f'    internal const string Family = "{properties["UpgradeCode"]}";\n'
            f'    internal const string RootComponent = "{guid(".")}";\n'
            '}\n',
            encoding="ascii",
        )
        staged = scratch / output.name
        subprocess.run(
            [str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/warnaserror",
             "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
             f"/out:{staged}", f"/win32icon:{icon}", f"/resource:{bundled},MeteorCraft.msi",
             str(recipe / "Setup.cs"), str(info), str(identity)],
            check=True,
        )
        # The private build directory has an owner-only Windows ACL. Publish
        # through a sibling file so the EXE inherits the output directory ACL.
        published = None
        try:
            with NamedTemporaryFile(dir=output.parent, prefix=".setup-publish-", delete=False) as stream:
                published = Path(stream.name)
                with staged.open("rb") as binary:
                    shutil.copyfileobj(binary, stream, 1024 * 1024)
            published.rename(output)
        finally:
            if published is not None:
                published.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--msi", type=Path, help="Reuse an existing MSI for the same frozen release")
    args = parser.parse_args()
    artifact = args.output.resolve()
    build(args.freeze.resolve(), artifact, args.msi)
    print(artifact, artifact.stat().st_size, digest(artifact), flush=True)
