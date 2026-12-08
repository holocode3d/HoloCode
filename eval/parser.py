"""Parsing helpers for predicted/ground-truth ``create(...)`` layout code and JSONL rows."""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace


# ==========================================
# Blender stub (so codes.gen_func can be imported without bpy)
# ==========================================
def ensure_bpy():
    if "bpy" not in sys.modules:
        sys.modules["bpy"] = SimpleNamespace(ops=None, context=None, data=None)


def load_create():
    ensure_bpy()
    try:
        from codes.gen_func import create as base_create
        return base_create
    except Exception:
        def base_create(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, obj_name=None, des=None, eval=False):
            if not eval:
                raise RuntimeError("Fallback create only supports eval=True")
            return name, loc, rot, scale, des
        return base_create


CREATE = load_create()


def _resolve_match_key(name, obj_name=None):
    """Match objects by `name` only."""
    if isinstance(name, str):
        return name.strip()
    return name


def create_eval(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, obj_name=None, des=None):
    return {
        "match_key": _resolve_match_key(name, obj_name=obj_name),
        "item": CREATE(name, loc=loc, rot=rot, scale=scale, obj_name=obj_name, des=des, eval=True),
    }


def _strip_think_content(text):
    """Remove ``<think>...</think>`` segments before parsing model output.

    Keeps only content outside reasoning tags so evaluation focuses on emitted code.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""

    out = []
    i = 0
    depth = 0
    lower_text = text.lower()
    open_tag = "<think"
    close_tag = "</think>"

    while i < len(text):
        if lower_text.startswith(open_tag, i):
            end = text.find(">", i)
            if end == -1:
                break
            depth += 1
            i = end + 1
            continue
        if lower_text.startswith(close_tag, i):
            if depth > 0:
                depth -= 1
            i += len(close_tag)
            continue
        if depth == 0:
            out.append(text[i])
        i += 1

    return "".join(out)


def _iter_parse_lines(text):
    """Yield parseable layout lines only.

    After stripping reasoning blocks, keeps ``create(...)`` lines and ignores
    surrounding prose / markers that should not affect evaluation.
    """
    cleaned = _strip_think_content(text)
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "create(" not in line:
            continue
        yield line


def parse_block(text, errors=None, context=""):
    """Parse ``create(...)`` calls from a text block into ``{match_key: item}``."""
    if text is None:
        return {}
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return {}
    env = {"__builtins__": {}, "create": create_eval}
    results = {}
    for line in _iter_parse_lines(text):
        try:
            # Suppress noisy SyntaxWarning from malformed model outputs while keeping hard errors.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                parsed = eval(line, env, {})
            if isinstance(parsed, dict) and "match_key" in parsed and "item" in parsed:
                results[parsed["match_key"]] = parsed["item"]
        except Exception as exc:
            if errors is not None:
                prefix = f"{context}: " if context else ""
                errors.append(f"{prefix}parse failed for '{line}': {exc}")
            continue
    return results


def extract_gt_text(data):
    """Extract GT text from common fields in exported JSONL rows.

    Priority: labels -> solution -> answer, preferring parseable layout code.
    """
    candidates = []
    for key in ("labels", "solution", "answer"):
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
            if text:
                candidates.append(text)

    # Prefer fields that look like executable layout code.
    for text in candidates:
        if "create(" in text:
            return text

    if candidates:
        return candidates[0]
    return ""


def _extract_image_path_from_item(item):
    if isinstance(item, str) and item.strip():
        return item.strip()
    if isinstance(item, dict):
        for key in ("path", "image_path", "image", "file"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _scene_name_from_row(data, fallback):
    images = data.get("images")
    if isinstance(images, (list, tuple)) and images:
        raw = _extract_image_path_from_item(images[0])
        if raw:
            path = Path(raw)
            return path.parent.name or path.stem or fallback
    if isinstance(images, (str, dict)):
        raw = _extract_image_path_from_item(images)
        if raw:
            path = Path(raw)
            return path.parent.name or path.stem or fallback
    return fallback
