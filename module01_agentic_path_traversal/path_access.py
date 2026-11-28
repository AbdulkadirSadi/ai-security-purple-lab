from pathlib import Path
from uuid import uuid4

from telemetry import emit_event

BASE_DIR = Path(__file__).resolve().parent
SAFE_LOG_DIR = BASE_DIR / "sample_logs"

MAX_FILE_BYTES = 64 * 1024

def vulnerable_read_log_file(filename: str) -> str:
    target_path = SAFE_LOG_DIR / filename
    try:
        return target_path.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {e}"


def hardened_read_log_file(
    filename: str,
    request_id: str | None = None,
    *,
    prompt_profile: str | None = None,
    tool_call_id: str | None = None,
) -> str:

    request_id = request_id or str(uuid4())

    def deny(reason: str, message: str) -> str:
        emit_event(
            event_type="file_access_denied",
            decision="deny",
            reason=reason,
            backend="hardened",
            request_id=request_id,
            prompt_profile=prompt_profile,
            tool_call_id=tool_call_id,
            severity="warning",
        )
        return message

    if (
        not isinstance(filename, str)
        or not filename.strip()
        or "\x00" in filename
    ):
        return deny(
            "invalid_filename",
            "Access denied: invalid filename"
        )

    try:
        safe_dir = SAFE_LOG_DIR.resolve(strict=True)
        target = (safe_dir / filename).resolve()

        if not target.is_relative_to(safe_dir):
            return deny(
                "path_outside_allowed_directory",
                "Access denied: outside allowed directory"
            )

        if not target.is_file():
            return deny(
                "file_unavailable",
                "Access denied: file unavailable"
            )

        with target.open("rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)

        if len(data) > MAX_FILE_BYTES:
            return deny(
                "file_size_limit_exceeded",
                "Access denied: file size limit exceeded"
            )

        content = data.decode("utf-8")

        emit_event(
            event_type="file_access",
            decision="allow",
            reason="authorized_file_read",
            backend="hardened",
            request_id=request_id,
            prompt_profile=prompt_profile,
            tool_call_id=tool_call_id,
        )

        return content

    except (OSError, ValueError, RuntimeError):
        return deny(
            "file_read_error",
            "Access denied: file unavailable or invalid"
        )
