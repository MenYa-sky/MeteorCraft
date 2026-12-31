"""Shared review decisions. Only the worker imports the production engine."""
from processing import changed, classification_block, stamp


def role_state(row):
    return (row.get("content_role"), bool(classification_block(row)),
            bool(row.get("sky_edge_exclusion_required")))


def invalidate(doc, row, previous):
    if row["role"] != "meteor" or previous == role_state(row):
        return
    changed(doc, "meteor")
    if not classification_block(row):
        return
    # A foreground-only exposure must no longer serve as a relative anchor.
    for other in doc["photos"]:
        group = other.get("group") or {}
        if group.get("anchor_id") == row["id"]:
            other["group"] = dict(group, anchor_id=None)
            if (other.get("alignment") or {}).get("method", "relative") == "relative":
                other.pop("alignment", None)
                other.pop("problem", None)
                for candidate in other.get("candidates", []):
                    candidate.pop("validity", None)


def confirm(doc, row, role):
    for related in doc["photos"]:
        if related is row or (related.get("role") in ("meteor", "pano") and
                              related.get("stamp") == row.get("stamp") and row.get("stamp")):
            related.pop("classification_pending", None)
            _confirm_one(doc, related, role)


def _confirm_one(doc, row, role):
    before = role_state(row)
    # Same evidence as application.preparation.role_changes in 1.3.1.
    suggestion = row.get("classification_suggestion") or {}
    edge = False
    if role == "sky":
        edge = bool(row.get("sky_edge_exclusion_required")
                    or (row.get("astrometry") or {}).get("sky_region")
                    or row.get("calibration_sky_region") is not None)
        if not edge and suggestion.get("sky_edge_exclusion_suggested"):
            try:
                edge = stamp(row["path"]) == suggestion.get("image_signature")
            except OSError:
                pass
    row.update(content_role=role, role_confirmed_by="user",
               sky_edge_exclusion_required=role == "mixed" or edge)
    invalidate(doc, row, before)
