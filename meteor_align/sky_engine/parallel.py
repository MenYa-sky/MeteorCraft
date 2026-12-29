"""Per-pool limits inherited only by the isolated desktop preview worker."""
import os
from concurrent.futures import ThreadPoolExecutor


def bounded(requested):
    limit = os.environ.get("MC_PREVIEW_WORKERS")
    return min(requested, max(1, int(limit))) if limit else requested


def preview_pool(max_workers, **options):
    return ThreadPoolExecutor(max_workers=bounded(max_workers), **options)
