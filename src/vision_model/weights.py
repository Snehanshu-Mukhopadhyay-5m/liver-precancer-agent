import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_WEIGHTS_URL = (
    "https://github.com/Snehanshu-Mukhopadhyay-5m/liver-precancer-agent/"
    "releases/download/v1.0.0/champion_unet.pth"
)
MIN_VALID_BYTES = 10 * 1024 * 1024  # 10 MB guard against HTML 404/error pages


def ensure_champion_weights(
    weights_path: str | Path,
    url: str | None = None,
    timeout_sec: int = 120,
) -> Path:
    """Return local path to champion_unet.pth, downloading atomically if absent."""
    target = Path(weights_path)
    if target.exists() and target.stat().st_size >= MIN_VALID_BYTES:
        return target

    download_url = (url or os.getenv("UNET_WEIGHTS_URL") or DEFAULT_WEIGHTS_URL).strip()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")

    req = urllib.request.Request(
        download_url,
        headers={"User-Agent": "liver-precancer-agent/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

        size_bytes = tmp_path.stat().st_size
        if size_bytes < MIN_VALID_BYTES:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded file too small ({size_bytes} bytes). "
                "Verify the v1.0.0 GitHub Release asset is public and named champion_unet.pth."
            )

        os.replace(tmp_path, target)
        return target
    except (urllib.error.URLError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download vision weights from {download_url}. "
            "Publish models/champion_unet.pth to GitHub Releases v1.0.0 or set UNET_WEIGHTS_URL."
        ) from exc
