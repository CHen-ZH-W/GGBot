"""Bounded upload persistence shared by chat and research routes."""

from pathlib import Path

from fastapi import HTTPException, UploadFile

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


async def save_upload(upload: UploadFile, destination: Path, limit: int = MAX_UPLOAD_BYTES) -> int:
    size = 0
    created = False
    try:
        with destination.open("xb") as output:
            created = True
            while chunk := await upload.read(64 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail="File exceeds the upload size limit")
                output.write(chunk)
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()
    return size
