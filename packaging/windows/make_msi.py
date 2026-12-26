"""Build a per-user x64 MSI from a verified freeze. Requires CPython 3.10 x64."""
import ctypes
import hashlib
import json
import msilib
from msilib import schema, sequence
from pathlib import Path
import re
import struct
import sys
import tempfile
import uuid


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def guid(key):
    return "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, "MeteorCraft/windows-x64/user/" + key)).upper() + "}"


def file_version(path):
    if path.suffix.lower() not in {".dll", ".exe", ".pyd"}:
        return None
    version = ctypes.create_unicode_buffer(256)
    length = ctypes.c_ulong(len(version))
    result = ctypes.windll.msi.MsiGetFileVersionW(str(path), version, ctypes.byref(length), None, None)
    if result == 1006:  # ERROR_FILE_INVALID: no version resource
        return None
    if result:
        raise OSError(result, f"Could not read MSI file version: {path}")
    return version.value or None


def build(freeze, output):
    if output.exists() or struct.calcsize("P") != 8:
        raise ValueError("Use an empty output filename and a 64-bit build interpreter")
    manifest = json.loads((freeze / "manifest.json").read_text("utf8"))
    ico_key = "recipe/MeteorCraft.ico"
    ico_path = freeze / ico_key
    if ico_key not in manifest["files"] or not ico_path.is_file() or not ico_path.stat().st_size:
        raise ValueError(f"Missing frozen icon: {ico_key}")
    payload = freeze / "payload"
    files = sorted(p for p in payload.rglob("*") if p.is_file())
    actual = {p.relative_to(freeze).as_posix() for p in files}
    if actual != {key for key in manifest["files"] if key.startswith("payload/")}:
        raise ValueError("The frozen installation file list has changed")
    for key, sha in manifest["files"].items():
        path = (freeze / key).resolve()
        if not path.is_relative_to(freeze) or digest(path) != sha:
            raise ValueError(f"Frozen input changed: {key}")
    version = manifest["version"]
    application = payload / "src/meteorcraft_ui/__init__.py"
    if (not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
            or not application.is_file()
            or f'__version__ = "{version}"' not in application.read_text("utf8").splitlines()):
        raise ValueError("Unexpected release version")
    rc = manifest.get("rc")
    if rc is not None and not (isinstance(rc, int) and 1 <= rc <= 999):
        raise ValueError("Unexpected release candidate number")
    label = f"{version}-rc{rc}" if rc else version  # MSI compares only the numeric version; the rc gets its own product ID
    output.parent.mkdir(parents=True, exist_ok=True)
    db = msilib.init_database(str(output), schema, "MeteorCraft "+label, guid(label), version, "MeteorCraft")
    info = db.GetSummaryInformation(20)
    info.SetProperty(msilib.PID_WORDCOUNT,10)   # Compressed, non-elevated install
    info.SetProperty(msilib.PID_TEMPLATE,"x64;1033")
    info.Persist()
    def rows(table, values):
        msilib.add_data(db, table, values)
    icon_name = "MeteorCraft.ico"
    rows("Icon", [(icon_name, msilib.Binary(str(ico_path)))])
    rows("Property", [("UpgradeCode",guid("family")),("ARPNOMODIFY","1"),("DefaultUIFont","AppFont"),
                      ("ARPPRODUCTICON",icon_name)])
    rows("Property", [("SecureCustomProperties", "OLDERPRODUCTS;NEWERPRODUCTS")])
    rows("Upgrade", [(guid("family"), None, version, None, 1 | 512, None, "OLDERPRODUCTS"),  # 512: same version replaces (rc to rc, rc to final)
                     (guid("family"), version, None, None, 2, None, "NEWERPRODUCTS")])
    rows("LaunchCondition", [("Installed OR NOT NEWERPRODUCTS", "A newer MeteorCraft version is already installed.")])
    rows("LaunchCondition",[("NOT ALLUSERS AND VersionNT64", "Use a per-user installation on 64-bit Windows.")])
    rows("TextStyle",[("AppFont","Segoe UI",9,None,0)])
    rows("Directory",[("TARGETDIR",None,"SourceDir"),("LocalAppDataFolder","TARGETDIR","."),
                      ("ProgramsDir","LocalAppDataFolder","Programs"),("INSTALLDIR","ProgramsDir","METEOR~1|MeteorCraft"),
                      ("ProgramMenuFolder","TARGETDIR","."),("DesktopFolder","TARGETDIR",".")])
    rows("Feature",[("Application",None,"MeteorCraft "+label,"Panorama and meteor desktop application",1,1,"INSTALLDIR",0)])
    association = "ProjectAssociation"
    # Per-user 64-bit component with an HKCU registry key path.
    rows("Component", [(association, guid("project-association"), "INSTALLDIR", 256 | 4, None, "ProjectType")])
    rows("FeatureComponents", [("Application", association)])
    project_key = r"Software\Classes\MeteorCraft.Project"
    rows("Registry", [
        ("ProjectExtension", 1, r"Software\Classes\.mcproj", None, "MeteorCraft.Project", association),
        ("ProjectType", 1, project_key, None, "MeteorCraft Project", association),
        ("ProjectIcon", 1, project_key + r"\DefaultIcon", None, "[INSTALLDIR]MeteorCraft.exe,0", association),
        ("ProjectOpen", 1, project_key + r"\shell\open\command", None,
         '"[INSTALLDIR]MeteorCraft.exe" "%1"', association),
    ])
    rows("AdminExecuteSequence", sequence.AdminExecuteSequence)
    rows("InstallExecuteSequence", [(action, condition, {"RemoveExistingProducts": 1510, "LaunchConditions": 300}.get(action, position))
                                    for action, condition, position in sequence.InstallExecuteSequence])
    rows("InstallUISequence",[("FindRelatedProducts",None,200),("LaunchConditions",None,300),("CostInitialize",None,800),("FileCost",None,900),("CostFinalize",None,1000),
                              ("Welcome","NOT Installed",1100),("ExecuteAction",None,1300)])
    dialog = msilib.Dialog(db,"Welcome",50,50,305,104,3,f"MeteorCraft {label} Setup","Install","Install","Cancel")
    dialog.text("Description",12,14,280,46,3,
                f"Install MeteorCraft {label} (64-bit) for this Windows user. Setup creates Start menu and Desktop shortcuts.")
    dialog.pushbutton("Install",155,70,65,20,3,"Install","Cancel").event("EndDialog","Return")
    dialog.pushbutton("Cancel",226,70,65,20,3,"Cancel","Install").event("EndDialog","Exit")
    directories = {payload:"INSTALLDIR"}
    components = {}
    def directory(path):
        if path not in directories:
            parent = directory(path.parent)
            ident = f"D{len(directories):07X}"
            directories[path] = ident
            rows("Directory",[(ident,parent,ident+"|"+path.name)])
        return directories[path]
    cabinet = []
    batch_bytes = 0
    disk = 0
    def store_cabinet(temp, last):
        nonlocal disk
        disk += 1
        name = f"part{disk}.cab"
        path = temp / name
        msilib.FCICreate(str(path),cabinet)
        msilib.add_stream(db,name,str(path))
        rows("Media",[(disk,last,None,"#"+name,None,None)])
        db.Commit()
        cabinet.clear()
        path.unlink()
    with tempfile.TemporaryDirectory(dir=output.parent,prefix="cab-") as scratch:
        for n,path in enumerate(files,1):
            size = path.stat().st_size
            if cabinet and batch_bytes + size > 128 * 1024**2:
                store_cabinet(Path(scratch),n-1)
                batch_bytes = 0
            ident = f"F{n:07X}"
            dest = directory(path.parent)
            if dest not in components:
                component = "C"+dest
                rows("Component",[(component,guid(path.parent.relative_to(payload).as_posix()),dest,256,None,ident)])
                rows("FeatureComponents",[("Application",component)])
                components[dest] = component
            rows("File",[(ident,components[dest],ident+"|"+path.name,size,file_version(path),None,512,n)])
            cabinet.append((str(path),ident))
            batch_bytes += size
        store_cabinet(Path(scratch),len(files))
    shortcuts = [("StartMeteorCraft", "ProgramMenuFolder", f"METEOR~1|MeteorCraft {label}"),
                 ("DesktopMeteorCraft", "DesktopFolder", "METEOR~2|MeteorCraft")]
    rows("Shortcut", [(shortcut, folder, name, components["INSTALLDIR"], "[INSTALLDIR]MeteorCraft.exe",
                       None, None, None, icon_name, 0, 1, "INSTALLDIR")
                      for shortcut, folder, name in shortcuts])
    db.Commit()
    db.Close()


if __name__ == "__main__":
    artifact = Path(sys.argv[2]).resolve()
    build(Path(sys.argv[1]).resolve(), artifact)
    print(artifact, artifact.stat().st_size, digest(artifact), flush=True)
