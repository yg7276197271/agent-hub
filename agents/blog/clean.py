"""Make model-written Markdown safe to show and download (AD-13). Code blocks are left as written."""
from __future__ import annotations

import re
from typing import Callable

_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\](\([^)]*\)|\[[^\]]*\])")
_REF_DEF = re.compile(r"(?m)^[ \t]*\[[^\]]+\]:[ \t]*\S+.*$")
_HTML = re.compile(r"<!--.*?-->|</?[A-Za-z][^>]*>|<(?:https?|mailto):[^>]*>", re.DOTALL)
_LINK = re.compile(r"\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)")
_BARE = re.compile(r"(?<!\]\()\bhttps?://[^\s)\]>\"']+")


def map_prose(text: str, change: Callable[[str], str]) -> str:
    """Apply `change` to everything outside fenced and inline code."""
    parts = _CODE.split(text)
    return "".join(part if i % 2 else change(part) for i, part in enumerate(parts))


def close_fences(text: str) -> str:
    """A reply cut off inside a code block must not swallow the sections after it."""
    fences = sum(1 for line in text.splitlines() if line.lstrip().startswith("```"))
    return f"{text}\n```" if fences % 2 else text


def clean(text: str, allowed_urls: set[str]) -> str:
    """Drop images, raw HTML and any link that did not come from the search."""

    def scrub(part: str) -> str:
        part = _IMAGE.sub("", part)
        part = _REF_DEF.sub("", part)
        part = _HTML.sub("", part)
        part = _LINK.sub(lambda m: m.group(0) if m.group(2) in allowed_urls else m.group(1), part)
        return _BARE.sub(lambda m: m.group(0) if m.group(0).rstrip(".,;:") in allowed_urls else "", part)

    return map_prose(text, scrub)


def escape_dollars(text: str) -> str:
    """For display only: plain dollar amounts must not render as LaTeX."""
    return map_prose(text, lambda part: part.replace("$", "\\$"))
