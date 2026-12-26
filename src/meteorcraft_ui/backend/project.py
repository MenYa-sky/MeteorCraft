"""Load the existing project's persistence functions from a verified root."""

from meteor_align.i18n import tr
import importlib
import sys
from pathlib import Path
from threading import RLock

from .materials import read_material_preview, scan_materials
from .panorama import PanoramaBackend
from .preparation import PreparationBackend

_IMPORT_LOCK = RLock()


def _verify_loaded_modules(package_root: Path) -> None:
    for name, module in tuple(sys.modules.items()):
        if name == "meteor_align" or name.startswith("meteor_align."):
            origin = getattr(module, "__file__", None)
            if not origin or not Path(origin).resolve().is_relative_to(package_root):
                raise ValueError(tr("已加载的 {name} 不属于指定的后端目录，请重启应用。", name=name))


class ProjectBackend:
    def __init__(self, backend_root: Path | str):
        root = Path(backend_root).expanduser().resolve(strict=True)
        package_root = (root / "meteor_align").resolve()
        module_path = (package_root / "project.py").resolve()
        input_path = (package_root / "image_input.py").resolve()
        if (
            not package_root.is_relative_to(root)
            or not module_path.is_relative_to(package_root)
            or not (package_root / "__init__.py").is_file()
            or not module_path.is_file()
            or not input_path.is_relative_to(package_root)
            or not input_path.is_file()
        ):
            raise ValueError(tr("指定目录中缺少 meteor_align 工程后端：{root}", root=root))

        with _IMPORT_LOCK:
            _verify_loaded_modules(package_root)
            import_root = str(root)
            sys.path.insert(0, import_root)
            try:
                module = importlib.import_module("meteor_align.project")
                image_input = importlib.import_module("meteor_align.image_input")
                usage = importlib.import_module("meteor_align.material_usage")
                _verify_loaded_modules(package_root)
                if Path(image_input.__file__).resolve() != input_path:
                    raise ValueError(tr("TIFF 验证模块的实际来源与指定目录不一致。"))
                if Path(module.__file__).resolve() != module_path:
                    raise ValueError(tr("工程后端的实际来源与指定目录不一致。"))
            finally:
                sys.path.remove(import_root)

        self._root = root
        self._package_root = package_root
        self._preparation = None
        self._panorama = None
        self._meteors = None
        self._export = None
        self.signature = module.signature
        self._load = module.load_project
        self.load_document = module.load_project_data
        self._save = module.save_project
        self._validate_page = image_input.validate_page
        self._display_rgb = module.display_rgb
        self.belongs = usage.belongs
        self.enabled = usage.enabled

    @property
    def preparation(self) -> PreparationBackend:
        with _IMPORT_LOCK:
            _verify_loaded_modules(self._package_root)
            if self._preparation is None:
                names = (
                    "astrometry", "auto_classify", "batch_solver", "catalog_solver",
                    "local_prepare", "local_projection",
                    "project", "runtime", "sky_region", "storage",
                )
                self._preparation = PreparationBackend(self._root, self._verified_imports(names))
            return self._preparation

    @property
    def panorama(self) -> PanoramaBackend:
        with _IMPORT_LOCK:
            _verify_loaded_modules(self._package_root)
            if self._panorama is None:
                names = (
                    "project", "runtime", "local_projection", "panorama_target",
                    "review_geometry", "final_export",
                )
                self._panorama = PanoramaBackend(self._root, self._verified_imports(names), self.preparation)
            return self._panorama

    @property
    def meteors(self):
        from .meteors import MeteorBackend

        with _IMPORT_LOCK:
            _verify_loaded_modules(self._package_root)
            if self._meteors is None:
                names = (
                    "astrometry", "core", "detail_cache", "image_input", "meteor_coverage",
                    "meteor_background", "meteor_detect", "final_export", "project", "runtime",
                )
                self._meteors = MeteorBackend(self._root, self._verified_imports(names), self.preparation)
            return self._meteors

    def _verified_imports(self, names):
        modules = {}
        for name in names:
            expected = (self._package_root / f"{name}.py").resolve(strict=True)
            if not expected.is_relative_to(self._package_root):
                raise ValueError(tr("后台模块不属于指定目录：{name}", name=name))
            module = importlib.import_module(f"meteor_align.{name}")
            if Path(module.__file__).resolve() != expected:
                raise ValueError(tr("后台模块的实际来源与指定目录不一致：{name}", name=name))
            modules[name] = module
        _verify_loaded_modules(self._package_root)
        return modules

    def create_srgb_working_copy(self, source, destination):
        with _IMPORT_LOCK:
            convert = self._verified_imports(("working_image",))["working_image"].create_srgb_working_copy
        return convert(source, destination)

    @property
    def export(self):
        from .export import ExportBackend

        with _IMPORT_LOCK:
            _verify_loaded_modules(self._package_root)
            if self._export is None:
                self._export = ExportBackend(self)
            return self._export

    def load(self, path: Path) -> dict:
        return self._load(path)

    def save(self, path: Path, project: dict) -> None:
        self._save(path, project)

    def scan_materials(self, paths, progress=None, cancelled=None, *, allow_ha=False) -> dict:
        return scan_materials(paths, self._validate_page, progress, cancelled, allow_ha=allow_ha)

    def read_material_preview(self, path: str | Path, *, allow_ha=False):
        return read_material_preview(path, self._display_rgb, self._validate_page, allow_ha=allow_ha)
