# transcription_api/main.py
import os
import uuid
import shutil
import tempfile
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from dotenv import load_dotenv
from faster_whisper import WhisperModel
import httpx # Import the async HTTP client library
from starlette.background import BackgroundTasks
import logging

# Set up logging for better debugging in Cloud Run logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI(
    title="Faster Whisper Urdu Transcription API (Signed URL)",
    description="API for transcribing audio from a signed URL exclusively in Urdu using Faster Whisper.",
    version="1.0.2",
)

# === Faster Whisper Model Initialization ===
# 'large-v2' is generally more accurate but slower.
# We'll use 'medium' as a good balance for accuracy and speed.
WHISPER_MODEL_SIZE = "medium"
# Cloud Run typically offers CPU-only instances for lower cost,
# but can be configured with GPUs for significant speedup.
# We'll set the device to "cuda" if a GPU is available,
# otherwise fall back to "cpu". This is crucial for latency.
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
# "float16" offers a good balance of speed and accuracy on GPUs,
# while "int8" is better for CPUs. We'll make this device-dependent.
WHISPER_COMPUTE_TYPE = "float16" if WHISPER_DEVICE == "cuda" else "int8"
# Note: In Cloud Run, you must explicitly select a GCE GPU machine type to use "cuda".

whisper_model = None

@app.on_event("startup")
def on_startup():
    global whisper_model
    try:
        logger.info(f"Loading Faster Whisper model: {WHISPER_MODEL_SIZE} on {WHISPER_DEVICE} with {WHISPER_COMPUTE_TYPE} compute type...")
        whisper_model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE
        )
        logger.info("Faster Whisper model loaded successfully.")
    except Exception as e:
        logger.error(f"CRITICAL ERROR: Failed to load Faster Whisper model: {e}")
        whisper_model = None

# === Pydantic model for incoming request body ===
class TranscriptionRequest(BaseModel):
    signed_url: HttpUrl

def cleanup_file(file_path: str):
    """Deletes a temporary file."""
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info(f"Cleaned up temporary file: {file_path}")

@app.post("/transcribe")
async def transcribe_audio_endpoint(request: TranscriptionRequest, background_tasks: BackgroundTasks):
    
    tmp_audio_path = None
    
    # 1. Download the audio file from the signed URL
    async with httpx.AsyncClient() as client:
        try:
            async with client.stream("GET", str(request.signed_url), follow_redirects=True) as response:
                response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)

                # Create a unique temporary file path
                tmp_dir = tempfile.mkdtemp()
                file_name = f"{uuid.uuid4()}.wav" # Ensure a .wav extension for consistency
                tmp_audio_path = os.path.join(tmp_dir, file_name)

                with open(tmp_audio_path, "wb") as tmp_file:
                    async for chunk in response.aiter_bytes():
                        tmp_file.write(chunk)
        except httpx.HTTPError as e:
            raise HTTPException(status_code=400, detail=f"Failed to download audio file from URL: {e}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"An unexpected error occurred during download: {e}")

    # 2. Perform Transcription
    try:
        if whisper_model is None:
            raise Exception("Whisper model is not loaded. Cannot perform transcription.")

        segments, info = whisper_model.transcribe(
            tmp_audio_path,
            language="ur",
            beam_size=5,
            vad_filter=True, # Filters out non-speech segments to prevent hallucinations
            temperature=0.0, # Using 0.0 temperature for deterministic and consistent output
        )
        
        transcription_text = ""
        for segment in segments:
            transcription_text += segment.text + " "

        transcription_text = transcription_text.strip()
        
        if not transcription_text:
            return {"transcription": "No speech detected."}

        return {"transcription": transcription_text}

    except Exception as e:
        logger.error(f"Transcription process failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription process failed: {e}")
    finally:
        # Ensure the temporary directory is cleaned up in the background
        if tmp_audio_path and os.path.exists(os.path.dirname(tmp_audio_path)):
            background_tasks.add_task(shutil.rmtree, os.path.dirname(tmp_audio_path))