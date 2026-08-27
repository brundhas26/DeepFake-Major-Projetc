import subprocess
import imageio_ffmpeg
import os
import sys

# ============================================================
# GET VIDEO PATH
# ============================================================

if len(sys.argv) < 2:
    print("ERROR: No video path provided.")
    sys.exit(1)

VIDEO_PATH = sys.argv[1]


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = "audio"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_AUDIO = os.path.join(
    OUTPUT_DIR,
    "test_audio.wav"
)


# ============================================================
# FFMPEG
# ============================================================

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()


command = [
    ffmpeg,
    "-i",
    VIDEO_PATH,
    "-vn",
    "-acodec",
    "pcm_s16le",
    "-ar",
    "16000",
    "-ac",
    "1",
    "-y",
    OUTPUT_AUDIO
]


# ============================================================
# EXTRACT
# ============================================================

print("Extracting audio...")
print("Video:", VIDEO_PATH)

result = subprocess.run(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)


if result.returncode != 0:

    print("ERROR: Audio extraction failed.")
    print(result.stderr)

    sys.exit(1)


print()
print("Audio extraction completed!")
print("Audio saved to:", OUTPUT_AUDIO)