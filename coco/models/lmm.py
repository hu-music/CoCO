"""LMM API adapter: APIMart audio-conditioned generation, polling and downloads.

Contract: docs.apimart.ai/en/api-reference/audios/suno/upload-cover.md
Never substitute the text-only generation endpoint for symbolic conditioning.
"""

import json
import os
from pathlib import Path
import time
import urllib.parse
import uuid

from coco.models.http_client import HttpClient, ServiceError


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class LMMClient:
    def __init__(self, client=None):
        self.http = client or HttpClient(os.environ.get("APIMART_BASE_URL", "https://api.apimart.ai/v1"),
            os.environ.get("APIMART_API_KEY"), direct=os.environ.get("COCO_DIRECT_NETWORK") == "1")

    def upload(self, audio):
        audio = Path(audio)
        if not 44 < audio.stat().st_size <= 15 * 1024 * 1024:
            raise ValueError("APIMart reference audio must be a valid WAV under 15MB")
        boundary = "coco_" + uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="condition.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n').encode() + audio.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        result = self.http.request("POST", "/uploads/audios?retention_days=3", body=body,
                                   content_type="multipart/form-data; boundary=" + boundary)
        url = result.get("url")
        if not isinstance(url, str) or urllib.parse.urlsplit(url).scheme not in {"http", "https"}:
            raise ServiceError("Upload did not return a public HTTP(S) audio URL")
        return url

    def submit(self, audio, intent, job_file, version="v6", duration=120):
        if version not in {"v6", "v6-wild", "v6-mini"} or not 10 <= duration <= 360:
            raise ValueError("LMM version/duration not supported by the documented APIMart contract")
        job_file = Path(job_file)
        if job_file.exists():
            raise ValueError("Job already exists; resume it rather than submitting a second paid task")
        url = self.upload(audio)
        tags = intent["lmm_prompt"] + "; " + json.dumps(intent["attributes"], ensure_ascii=False)
        payload = {"model": "suno", "version": version, "audio_url": url, "custom": True,
                   "instrumental": True, "tags": tags[:1000], "title": intent["title"][:80],
                   "duration_s": duration, "audio_format": "wav", "audio_weight": .8}
        job = {"phase": "submission_pending", "request": payload, "source_audio": str(Path(audio).resolve()),
               "tags_truncated": len(tags) > 1000, "endpoint": "/music/generations/uploadCover"}
        save(job_file, job)
        try:
            result = self.http.request("POST", job["endpoint"], payload)
            task_id = result["data"][0]["task_id"]
            if result.get("code") != 200 or not isinstance(task_id, str) or not task_id:
                raise ValueError("Invalid submission response")
        except (ServiceError, KeyError, IndexError, TypeError, ValueError):
            job["phase"] = "submission_unknown"
            save(job_file, job)
            raise ServiceError("LMM submission uncertain. Inspect APIMart logs before retrying; no paid POST was repeated") from None
        job.update(phase="submitted", task_id=task_id)
        save(job_file, job)
        return self.wait(job_file)

    def wait(self, job_file, timeout=1200, interval=5):
        job_file = Path(job_file)
        job = json.loads(job_file.read_text(encoding="utf-8"))
        task_id = job.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("No known task ID: inspect provider logs before creating another paid task")
        deadline = time.monotonic() + timeout
        while True:
            result = self.http.request("GET", "/music/tasks/" + urllib.parse.quote(task_id, safe=""))
            data = result.get("data", {})
            if result.get("code") != 200 or not isinstance(data, dict):
                raise ServiceError("Invalid task response; resume the existing task later")
            job.update(phase=data.get("status", "unknown"), latest_response=result)
            save(job_file, job)
            if job["phase"] == "failed":
                raise ServiceError("LMM task failed; see the saved task response")
            if job["phase"] == "completed":
                tracks = data.get("result", {}).get("music", [])
                if not tracks or not isinstance(tracks, list):
                    raise ServiceError("Completed LMM task contains no music results")
                files = []
                for index, track in enumerate(tracks, 1):
                    url = track.get("audio_url") if isinstance(track, dict) else None
                    if not url:
                        raise ServiceError("Completed music track has no audio_url")
                    destination = job_file.parent / f"lmm_{index}.audio"
                    self.http.download(url, destination)
                    header = destination.read_bytes()[:16]
                    extension = (".wav" if header[:4] == b"RIFF" and header[8:12] == b"WAVE"
                                 else ".m4a" if header[4:8] == b"ftyp"
                                 else ".mp3" if header[:3] == b"ID3" or
                                 (len(header) > 1 and header[0] == 255 and header[1] & 224 == 224) else None)
                    if extension is None:
                        raise ServiceError("Downloaded track has no supported audio signature")
                    actual = destination.with_suffix(extension)
                    destination.replace(actual)
                    files.append(str(actual.resolve()))
                job.update(phase="downloaded", files=files)
                save(job_file, job)
                return job
            if job["phase"] == "unknown":
                raise ServiceError("Provider reports unknown task status; preserve the ID and resume later")
            if time.monotonic() >= deadline:
                raise ServiceError("LMM polling timed out; resume lmm.job.json, do not resubmit")
            time.sleep(max(0, min(interval, deadline - time.monotonic())))
