"""Exercise real README sections without writing to the checkout or calling GitHub."""
import json
import unittest
from unittest.mock import patch

from scripts import update_readme_downloads as links


def release(version="1.2.3", mac=False, **extra):
    tag = f"v{version}" + ("-macos" if mac else "")
    name = f"MeteorCraft-{version}-" + ("macOS-arm64.pkg" if mac else "windows-x64.exe")
    return {
        "tag_name": tag, "published_at": "2026-01-01T00:00:00Z", "draft": False,
        "prerelease": False,
        "assets": [{"name": name, "size": 1048576, "state": "uploaded",
                    "browser_download_url": f"{links.RELEASES}/download/{tag}/{name}",
                    "digest": "sha256:" + "a" * 64}], **extra,
    }


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.current = [release(), release(mac=True)]

    def test_independent_versions_and_numeric_order(self):
        for mac in (False, True):
            with self.subTest(mac=mac):
                rows = [release("1.2.9", mac), release("1.2.10", mac), *self.current,
                        release("1.2.4", mac, published_at="2027-01-01T00:00:00Z")]
                packages = links.latest_installers(rows)
                self.assertEqual(packages["Windows"].version, "1.2.3" if mac else "1.2.10")
                self.assertEqual(packages["macOS"].version, "1.2.10" if mac else "1.2.3")

    def test_incomplete_or_unpublished_releases(self):
        for change in ({"draft": True}, {"prerelease": True}, {"published_at": None},
                       {"assets": []}, {"tag_name": "v1.3.0-rc1"}):
            with self.subTest(change=change):
                pkg = links.latest_installers([release("1.3.0", **change), *self.current])
                self.assertEqual(pkg["Windows"].version, "1.2.3")

    def test_bad_assets_and_foreign_urls_are_ignored(self):
        for change in ({"size": 0}, {"state": "starter"}, {"name": "source.zip"},
                       {"name": "MeteorCraft-1.2.4-macOS-arm64.pkg"},
                       {"browser_download_url": "https://example.org/file.pkg"}):
            with self.subTest(change=change):
                newer = release("1.3.0", True)
                newer["assets"][0].update(change)
                pkg = links.latest_installers([*self.current, newer])
                self.assertEqual(pkg["macOS"].version, "1.2.3")

    def test_no_suitable_package_stops_the_update(self):
        with self.assertRaises(ValueError):
            links.latest_installers([release()])

    def test_both_languages_keep_unmanaged_text_and_converge(self):
        packages = links.latest_installers([release("1.3.4"), release("1.5.7", True)])
        for filename, chinese in (("README.md", True), ("README.en.md", False)):
            with self.subTest(filename=filename):
                source = (links.ROOT / filename).read_text(encoding="utf-8")
                updated = links.render(source, packages, chinese)
                self.assertEqual(updated, links.render(updated, packages, chinese))
                for package in packages.values():
                    self.assertIn(package.url, updated)
                    self.assertIn(f"{links.RELEASES}/tag/{package.tag}", updated)
                self.assertIn("Get-FileHash .\\MeteorCraft-1.3.4-windows-x64.exe", updated)
                self.assertIn("shasum -a 256 MeteorCraft-1.5.7-macOS-arm64.pkg", updated)
                self.assertIn("下载 PKG" if chinese else "Download PKG", updated)
                self.assertEqual(updated.count("1.0 MiB"), 2)
                self.assertIn("a" * 64, updated)
                for key in ("badges", "table", "checks"):
                    source = links.replace_block(source, key, "")
                    updated = links.replace_block(updated, key, "")
                self.assertEqual(source, updated)

    def test_invalid_markers_cannot_truncate_the_document(self):
        start, end = "<!-- installers:table -->", "<!-- /installers:table -->"
        for broken in (start, start + start + end, end + start, start + "<!-- note -->" + end):
            with self.assertRaises(ValueError):
                links.replace_block(broken, "table", "new")

    def test_missing_english_marker_prevents_partial_update_across_pages(self):
        pages = json.dumps([[release("9.1.1")], [release("8.2.2", True)]])
        original = (links.ROOT / "README.md").read_text(encoding="utf-8")
        with patch.object(links.subprocess, "check_output", return_value=pages), \
                patch.object(links.Path, "read_text", side_effect=[original, "invalid"]), \
                patch.object(links.Path, "write_text") as write:
            with self.assertRaisesRegex(ValueError, "markers"):
                links.main()
            write.assert_not_called()
