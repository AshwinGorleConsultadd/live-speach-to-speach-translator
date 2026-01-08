import time
import queue
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from termcolor import colored
from elevenlabs import ElevenLabs, stream
from openai import OpenAI, APIError
from argostranslate import package, translate
import sys
import select
import tty
import termios

# ---------------- CONFIG ----------------
OPENAI_API_KEY = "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"
# ELEVENLABS_API_KEY = "sk_c78734a10678152dd7af01f34235f9064dab694eca2c8234"
ELEVENLABS_API_KEY = "sk_62e97b60a8b19b15c25027ac6e7edf62890fd21bc03b2095" # ashwin's api key


if not OPENAI_API_KEY:
    print(colored("\nFATAL ERROR: OPENAI_API_KEY not set.", 'red'))
    exit()
if not ELEVENLABS_API_KEY:
    print(colored("\nFATAL ERROR: ELEVENLABS_API_KEY not set.", 'red'))
    exit()

# ---------------- INIT CLIENTS ----------------
elevenlabs = ElevenLabs(api_key=ELEVENLABS_API_KEY)

try:
    client = OpenAI(api_key=OPENAI_API_KEY)
except Exception as e:
    print(colored(f"\nFATAL ERROR: Failed to initialize OpenAI client: {e}", 'red'))
    exit()

# Initialize Argos Translate (local translation)
print(colored("Loading Argos Translate models...", 'yellow'))
try:
    # Install and load English-Spanish translation package
    package.install_from_path('en-es')
    print(colored("Argos Translate loaded successfully!", 'green'))
except Exception as e:
    print(colored(f"Warning: Argos Translate setup failed: {e}", 'yellow'))
    print(colored("Will use OpenAI translation as fallback", 'yellow'))

# ---------------- AUDIO SETTINGS ----------------
SAMPLE_RATE = 44100
CHANNELS = 1
SPEECH_THRESHOLD = 450   # RMS above this = speech started (lowered for better detection)
SILENCE_THRESHOLD = 450   # RMS below this = silence (lowered for better detection)
SILENCE_CHUNKS = 20       # consecutive silent chunks (~1.0 sec) - more tolerant for long sentences
MIN_RECORDING_TIME = 2.0  # Minimum recording time in seconds (increased for long speeches)
MAX_RECORDING_TIME = 20.0 # Maximum recording time in seconds (increased for long speeches)
NATURAL_PAUSE_TIME = 2.0  # Time to wait for natural speech pauses (increased)
END_OF_SPEECH_TIME = 2.5  # Time to wait to confirm end of speech (increased for long speeches)
QUICK_END_TIME = 1.2     # Quick end detection for short phrases (increased)

# ---------------- FUNCTIONS ----------------
def speak_text_eleven_labs(text):
    """Speak text using ElevenLabs TTS (blocking)."""
    try:
        print(colored(f"[TTS] Generating speech...", 'yellow'))
        audio_stream = elevenlabs.text_to_speech.stream(
            text=text,
            voice_id="JBFqnCBsd6RMkjVDRZzb",
            # model_id="eleven_multilingual_v2"
            model_id="eleven_turbo_v2" , # ← Faster model
            voice_settings={
                "stability": 0.3,        # Lower = faster generation
                "similarity_boost": 0.3, # Lower = faster generation
                "style": 0.0,
                "use_speaker_boost": False  # Disable for faster generation
            }
        )
        print(colored(f"[TTS] Playing audio...", 'green'))
        stream(audio_stream)
        print(colored(f"[TTS] Audio playback completed!", 'green'))
    except Exception as e:
        print(colored(f"[TTS ERROR] ElevenLabs TTS failed: {e}", 'red'))
        print(colored("[TTS] Audio playback failed, but translation was successful", 'yellow'))
        print(colored(f"[TEXT ONLY] Translation: {text}", 'cyan', attrs=['bold']))

def get_translation_from_openai(text):
    """Detect language and translate to the other language (English <-> Spanish)."""
    print(colored(f"\n[AI] Detecting language and translating...", 'yellow'))

    system_prompt = (
        "You are an expert, concise translator. "
        "Detect the language of the user's text, then translate it to the other language "
        "(English <-> Spanish). "
        "Provide ONLY the translated text, no quotes or extra commentary."
    )

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0.0
        )
        return response.choices[0].message.content.strip()
    except APIError as e:
        print(colored(f"[AI ERROR] OpenAI API call failed: {e.status_code} - {e.response.text}", 'red'))
        return "Translation failed due to API error."
    except Exception as e:
        print(colored(f"[AI ERROR] Unexpected error: {e}", 'red'))
        return "Translation failed due to unexpected error."

def get_translation_from_argos(text, text_en, text_es):
    """Translate using Argos Translate (local - much faster than OpenAI)."""
    print(colored(f"\n[ARGOS] Local translation...", 'yellow'))
    
    try:
        # Determine source and target language based on recognition results
        if len(text_en) > len(text_es):
            # English was recognized better, translate to Spanish
            src_code = "en"
            dst_code = "es"
            print(colored(f"[ARGOS] Detected English -> Spanish", 'cyan'))
        else:
            # Spanish was recognized better, translate to English
            src_code = "es"
            dst_code = "en"
            print(colored(f"[ARGOS] Detected Spanish -> English", 'cyan'))
        
        # Perform translation using Argos
        translated = translate.translate(text, from_code=src_code, to_code=dst_code)
        print(colored(f"[ARGOS] Translation completed!", 'green'))
        return translated
        
    except Exception as e:
        print(colored(f"[ARGOS ERROR] Local translation failed: {e}", 'red'))
        print(colored("[ARGOS] Falling back to OpenAI translation...", 'yellow'))
        return get_translation_from_openai(text)


def numpy_to_speech_recognition_audio(numpy_audio, sample_rate):
    """Convert numpy array to speech_recognition.AudioData."""
    audio_bytes = numpy_audio.tobytes()
    return sr.AudioData(audio_bytes, sample_rate, 2)  # 2 bytes per sample


def record_with_enter():
    """Record audio when user presses Enter, stop when they press Enter again."""
    q = queue.Queue()
    recorded = []
    recording = False
    start_time = None

    def callback(indata, frames, time_info, status):
        if status:
            print(colored(f"[MIC ERROR] {status}", 'red'))
        if recording:
            q.put(indata.copy())

    print(colored("[MIC] Press ENTER to start recording, ENTER again to stop", 'cyan', attrs=['bold']))
    print(colored("[MIC] Waiting for ENTER press...", 'yellow'))

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16', callback=callback):
        while True:
            try:
                # Check if Enter key is pressed (non-blocking)
                if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if line.strip() == "":
                        if not recording:
                            recording = True
                            start_time = time.time()
                            print(colored("[MIC] Recording...", 'green'))
                        else:
                            # Enter pressed again, stop recording
                            recording = False
                            print()  # newline after timer
                            print(colored(f"[MIC] Recording stopped after {time.time() - start_time:.1f}s", 'yellow'))
                            break
                
                # Get audio data while recording
                if recording:
                    try:
                        chunk = q.get(timeout=0.01)
                        recorded.append(chunk)
                        elapsed = time.time() - start_time
                        print(colored(f"[MIC] Recording... {elapsed:.1f}s", 'green'), end="\r")
                    except queue.Empty:
                        continue
                else:
                    # Wait a bit before checking for input again
                    time.sleep(0.01)
                        
            except KeyboardInterrupt:
                print(colored("\n[MIC] Recording interrupted by user", 'red'))
                break

    if recorded:
        return np.concatenate(recorded, axis=0)
    else:
        return np.array([], dtype=np.int16)


# ---------------- MAIN LOOP ----------------
def main():
    r = sr.Recognizer()
    # Configure recognizer for better accuracy with long sentences
    r.energy_threshold = 400  # Lower energy threshold for better detection
    r.dynamic_energy_threshold = True
    r.dynamic_energy_adjustment_damping = 0.15
    r.dynamic_energy_ratio = 1.5
    r.pause_threshold = 1.4  # Longer pause threshold for long sentences
    r.operation_timeout = None
    r.phrase_threshold = 0.3
    r.non_speaking_duration = 1.0  # Longer non-speaking duration
    
    print(colored("--- Voice Translator with Argos + ElevenLabs TTS ---", 'cyan', attrs=['bold']))
    print(colored("Automatic language detection (English <-> Spanish)", 'magenta'))
    print(colored("🚀 LOCAL TRANSLATION: Argos Translate for faster response!", 'yellow'))
    print(colored("🎤 ENTER CONTROL: Press ENTER to start recording, ENTER again to stop!", 'green'))
    print(colored("Local translation + OpenAI fallback for reliability!", 'cyan'))
    print("-" * 50)

    while True:
        try:
            audio_data_numpy = record_with_enter()
        except Exception as e:
            print(colored(f"[MIC ERROR] Audio recording error: {e}", 'red'))
            continue

        if audio_data_numpy.size == 0:
            print(colored("[STT] No audio recorded. Try again.", 'red'))
            continue

        audio_data = numpy_to_speech_recognition_audio(audio_data_numpy, SAMPLE_RATE)

        # Try both English and Spanish
        try:
            text_en = r.recognize_google(audio_data, language="en-US")
        except (sr.UnknownValueError, sr.RequestError):
            text_en = ""

        try:
            text_es = r.recognize_google(audio_data, language="es-ES")
        except (sr.UnknownValueError, sr.RequestError):
            text_es = ""

        # Pick the one with more characters
        recognized_text = text_en if len(text_en) >= len(text_es) else text_es

        if not recognized_text:
            print(colored("[STT] Could not understand audio. Speak louder/clearer.", 'red'))
            continue

        print(colored(f"[INPUT] You said: {recognized_text}", 'white', attrs=['bold']))
        #translated_text = get_translation_from_openai(recognized_text)
        # Detect + Translate (using Argos for faster local translation)
        translated_text = get_translation_from_argos(recognized_text, text_en, text_es)
 
        # Display and speak translation (blocking)
        print(colored(f"[OUTPUT] Translation: {translated_text}", 'green', attrs=['bold']))
        speak_text_eleven_labs(translated_text)
        print("-" * 50)
        time.sleep(0.2)  # small delay before next recording


if __name__ == "__main__":
    print(colored("\nNOTE: Install required packages:", 'cyan'))
    print("pip install openai speechrecognition numpy sounddevice termcolor elevenlabs")
    main()