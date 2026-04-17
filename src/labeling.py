from __future__ import annotations

from pathlib import Path


def infer_label(file_path: str | Path) -> str | None:
    name = Path(file_path).name.lower()

    if name.startswith("aimchat") or name.startswith("aim_chat_"):
        return "aim_chat"
    if name.startswith("email"):
        return "email"
    if name.startswith("facebook_audio"):
        return "facebook_audio"
    if name.startswith("facebook_video"):
        return "facebook_video"
    if name.startswith("facebookchat") or name.startswith("facebook_chat_"):
        return "facebook_chat"
    return None
