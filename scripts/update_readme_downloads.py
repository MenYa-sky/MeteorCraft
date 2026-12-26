"""Refresh the two main-branch READMEs from public MeteorCraft releases."""
from __future__ import annotations

from meteor_align.i18n import tr
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO = "MenYa-sky/MeteorCraft"
RELEASES = f"https://github.com/{REPO}/releases"
ROOT = Path(__file__).resolve().parents[1]
FILES = {"Windows": "windows-x64.exe", "macOS": "macOS-arm64.pkg"}


@dataclass(frozen=True)
class Installer:
    version: str
    tag: str
    name: str
    size: int
    digest: str

    @property
    def url(self):
        return f"{RELEASES}/download/{self.tag}/{self.name}"


def latest_installers(releases):
    """Match by asset and numeric version, independent of GitHub's Latest flag."""
    selected = {}
    for release in releases:
        if release["draft"] or release["prerelease"] or not release["published_at"]:
            continue
        tag = release["tag_name"]
        match = re.fullmatch(r"v([0-9]+\.[0-9]+\.[0-9]+)(-macos)?", tag)
        if not match:
            continue
        version, mac_only = match.groups()
        for platform, suffix in FILES.items():
            if mac_only and platform != "macOS":
                continue
            name = f"MeteorCraft-{version}-{suffix}"
            for asset in release["assets"]:
                if asset["name"] != name or asset["state"] != "uploaded" or asset["size"] <= 0:
                    continue
                digest = asset.get("digest") or ""
                if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                    digest = ""
                package = Installer(version, tag, name, asset["size"], digest.removeprefix("sha256:"))
                if asset["browser_download_url"] != package.url:
                    continue
                # Prefer the dedicated macOS tag if both tags carry the same PKG.
                rank = (tuple(map(int, version.split("."))), bool(mac_only))
                if platform not in selected or rank > selected[platform][0]:
                    selected[platform] = rank, package
    missing = FILES.keys() - selected.keys()
    if missing:
        raise ValueError(f"No published installer for {sorted(missing)}. Leaving both READMEs intact.")
    return {key: selected[key][1] for key in FILES}


def replace_block(text, key, content):
    start, end = f"<!-- installers:{key} -->", f"<!-- /installers:{key} -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(end) < text.index(start):
        raise ValueError(f"Invalid README markers for {key}")
    before, _, rest = text.partition(start)
    old, _, after = rest.partition(end)
    if "<!--" in old:
        raise ValueError(f"Overlapping README markers for {key}")
    return before + start + "\n" + content + "\n" + end + after


def render(text, installers, chinese):
    badges, rows, checks = [], [], []
    rows.append(tr("| 平台与版本说明 | 安装包 | 大小 | 系统要求 |") if chinese else
                "| Platform and release notes | Installer | Size | Requirements |")
    rows.append("| --- | --- | ---: | --- |")
    requirements = {
        "Windows": tr("Windows 64 位（x64）") if chinese else "64-bit Windows (x64)",
        "macOS": tr("Apple Silicon，macOS 14 或更高版本") if chinese else "Apple Silicon, macOS 14 or later",
    }
    for platform in FILES:
        item = installers[platform]
        page = f"{RELEASES}/tag/{item.tag}"
        label = f"{platform} v{item.version}"
        badges.append(f'  <a href="{page}"><img src="https://img.shields.io/badge/'
                      f'{platform}-v{item.version}-5268d9?style=flat-square" alt="{label}" /></a>')
        extension = item.name.rsplit(".", 1)[1].upper()
        download = tr("下载") if chinese else "Download"
        rows.append(f"| [{label}]({page}) | [{download} {extension}]({item.url}) | "
                    f"{item.size / (1024 ** 2):.1f} MiB | {requirements[platform]} |")
        if platform == "Windows":
            block = f"```powershell\nGet-FileHash .\\{item.name} -Algorithm SHA256\n```"
        else:
            block = f"```bash\nshasum -a 256 {item.name}\n```"
        if item.digest:
            block += f"\n\nSHA-256 `{item.digest}`"
        checks.append(f"**{label}**\n\n{block}")
    text = replace_block(text, "badges", "\n".join(badges))
    text = replace_block(text, "table", "\n" + "\n".join(rows) + "\n")
    return replace_block(text, "checks", "\n" + "\n\n".join(checks) + "\n")


def main():
    pages = json.loads(subprocess.check_output([
        "gh", "api", "--paginate", "--slurp", f"repos/{REPO}/releases?per_page=100",
    ]))
    installers = latest_installers(r for page in pages for r in page)
    for item in installers.values():
        print(f"{item.name} ({item.size} bytes)")
    # Validate both languages before changing either file.
    edits = {}
    for filename in ("README.md", "README.en.md"):
        path = ROOT / filename
        original = path.read_text(encoding="utf-8")
        updated = render(original, installers, filename == "README.md")
        if original != updated:
            edits[path] = updated
    for path, updated in edits.items():
        path.write_text(updated, encoding="utf-8", newline="\n")
    print(f"Updated {len(edits)} README files.")


if __name__ == "__main__":
    main()
