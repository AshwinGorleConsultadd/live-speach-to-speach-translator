#!/usr/bin/env python3
# Realtime EN<->HI/ES with streaming translation - FIXED LANGUAGE ID
# - Now supports two modes:
#     1) --mode auto-hi-en  (Hindi/English)
#     2) --mode auto-es-en  (Spanish/English)

import argparse, json, os, queue, re, sys, threading, time, math
from typing import Optional, Tuple, List
import numpy as np

import sounddevice as sd
from vosk import Model, KaldiRecognizer, SetLogLevel

import argostranslate.package as argos_pkg
import argostranslate.translate as argos_trans

# ------------ Configuration & Constants ------------
SetLogLevel(-1)

SAMPLE_RATE = 16000
FRAME_SIZE = 512
VAD_THRESHOLD = 300
MIN_CONFIDENCE = 0.6

LANG_LABELS = {"en": "English", "hi": "Hindi", "es": "Spanish"}

# ------------ Console styles ------------
C_RESET="\033[0m"; C_DIM="\033[2m"; C_BOLD="\033[1m"; C_GREEN="\033[32m"; C_CYAN="\033[36m"; C_YELLOW="\033[33m"; C_RED="\033[31m"

def is_tty(): return sys.stdout.isatty()
def print_live(line: str):
    if is_tty():
        sys.stdout.write("\r" + line + " " * max(0, 80 - len(line)))
        sys.stdout.flush()
    else:
        print(line)

# ----------------------------------------
DEVANAGARI_RANGE = (0x0900, 0x097F)
SPANISH_DIACRITICS = set("áéíóúüñÁÉÍÓÚÜÑ")
SPANISH_PUNCT = set("¿¡")

EN_WORDS = re.compile(r'\b(the|and|is|are|was|were|this|that|with|for|have|has|had|to|in|on|of|it|you|we|they)\b', re.I)
HI_WORDS = re.compile(r'\b(है|हो|में|से|को|का|की|के|पर|यह|वह|तो|भी|नहीं|ही|और|मैं|हम|आप|तुम)\b', re.I)
ES_WORDS = re.compile(r'\b(el|la|los|las|de|y|que|en|no|es|por|para|con|un|una|yo|tú|usted|gracias|hola|como|más|sí|pero|sus|lo|al)\b', re.I)

def contains_devanagari(s: str) -> bool:
    return any(DEVANAGARI_RANGE[0] <= ord(ch) <= DEVANAGARI_RANGE[1] for ch in s)

def contains_spanish_markers(s: str) -> bool:
    return any(ch in SPANISH_DIACRITICS or ch in SPANISH_PUNCT for ch in s)

def get_hindi_character_ratio(text: str) -> float:
    if not text: return 0.0
    hindi_chars = sum(1 for ch in text if DEVANAGARI_RANGE[0] <= ord(ch) <= DEVANAGARI_RANGE[1])
    return hindi_chars / len(text)

def get_english_character_ratio(text: str) -> float:
    if not text: return 0.0
    english_chars = sum(1 for ch in text if 'a' <= ch.lower() <= 'z')
    return english_chars / len(text)

def detect_language_robust(text: str, recognizer_lang_hint: str = "en", allowed: Optional[List[str]] = None) -> str:
    """
    Robust heuristic language detection among en/hi/es.
    Optionally constrain to 'allowed' (e.g., ["en","hi"] or ["en","es"]).
    """
    text = (text or "").strip()
    if not text or len(text) < 2:
        return recognizer_lang_hint

    # Script or strong marker checks
    if contains_devanagari(text):
        cand = "hi"
    elif contains_spanish_markers(text):
        cand = "es"
    else:
        # Ratios and stopwords
        hindi_ratio = get_hindi_character_ratio(text)
        english_ratio = get_english_character_ratio(text)

        # Clear cases by script/ratio
        if hindi_ratio > 0.30:
            cand = "hi"
        elif english_ratio > 0.70:
            cand = "en"
        else:
            # Stopword votes
            en_hits = len(EN_WORDS.findall(text))
            hi_hits = len(HI_WORDS.findall(text))
            es_hits = len(ES_WORDS.findall(text))

            # Tie-break by hits then by structure
            votes = {"en": en_hits, "hi": hi_hits, "es": es_hits}
            cand = max(votes, key=votes.get)

            # If tie or all zero, use word length heuristic (Spanish often short function words)
            if votes[cand] == 0:
                words = text.split()
                if words:
                    avg_word_len = sum(len(w) for w in words) / len(words)
                    # Very short average -> likely es (due to many 'de', 'la', 'y', 'que', etc.)
                    if avg_word_len < 4.2:
                        cand = "es"
                    else:
                        cand = "en"  # neutral fallback

    # Restrict to allowed pair if provided
    if allowed and cand not in allowed:
        # Pick the closest allowed based on stopword hits
        en_hits = len(EN_WORDS.findall(text))
        hi_hits = len(HI_WORDS.findall(text))
        es_hits = len(ES_WORDS.findall(text))
        pref_order = sorted(
            ((code, {"en": en_hits, "hi": hi_hits, "es": es_hits}[code]) for code in allowed),
            key=lambda x: x[1],
            reverse=True
        )
        cand = pref_order[0][0] if pref_order else recognizer_lang_hint

    return cand

# ---------- Audio Processing ----------
class AudioProcessor:
    def __init__(self, sample_rate: int, vad_threshold: float):
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.silence_frames = 0
        self.in_speech = False
        
    def process_frame(self, audio_data: bytes) -> Tuple[bool, bytes]:
        energy = self._compute_energy(audio_data)
        has_speech = energy > self.vad_threshold
        
        if has_speech:
            self.silence_frames = 0
            if not self.in_speech:
                self.in_speech = True
        else:
            self.silence_frames += 1
            if self.in_speech and self.silence_frames > 10:
                self.in_speech = False
                return True, audio_data
                    
        return False, audio_data
    
    def _compute_energy(self, audio_data: bytes) -> float:
        if len(audio_data) < 2:
            return 0.0
        audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        squared = np.square(audio_array)
        mean_squared = np.mean(squared)
        return float(np.sqrt(mean_squared))

# ---------- Argos setup ----------
def ensure_argos_pairs(required_pairs: List[Tuple[str, str]]) -> bool:
    try:
        installed = {(p.from_code, p.to_code) for p in argos_pkg.get_installed_packages()}
    except Exception as e:
        print(f"{C_RED}Error: Cannot list installed packages: {e}{C_RESET}")
        return False

    needed = [p for p in required_pairs if p not in installed]
    if not needed:
        return True

    print(f"Installing missing translation pairs: {needed}")
    try:
        argos_pkg.update_package_index()
    except Exception:
        pass

    try:
        available = argos_pkg.get_available_packages()
    except Exception as e:
        print(f"{C_RED}Error: Cannot fetch available packages: {e}{C_RESET}")
        return False

    success = True
    for src, dst in needed:
        cands = [p for p in available if getattr(p, "from_code", None) == src and getattr(p, "to_code", None) == dst]
        if not cands:
            print(f"{C_RED}Error: Missing {src}->{dst}; please install manually{C_RESET}")
            success = False
            continue

        pkg = cands[0]
        try:
            print(f"Downloading {src}->{dst}...")
            dl_path = pkg.download()
            argos_pkg.install_from_path(dl_path)
            print(f"Successfully installed {src}->{dst}")
        except Exception as e:
            print(f"{C_RED}Error: Failed to install {src}->{dst}: {e}{C_RESET}")
            success = False

    return success

# ---------- Async Translator ----------
class AsyncTranslator:
    def __init__(self, debounce_ms: int = 150, min_chars: int = 3):
        self.debounce = debounce_ms / 1000.0
        self.min_chars = min_chars
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._latest = ("", "en", "hi")
        self._req_id = 0
        self._last_fire = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        with self._lock:
            self._running = False
            self._cv.notify_all()
        self._thread.join(timeout=1.0)

    def update(self, text: str, src: str, dst: str):
        text = text.strip()
        if len(text) < self.min_chars:
            return
        now = time.time()
        with self._lock:
            self._latest = (text, src, dst)
            if now - self._last_fire >= self.debounce:
                self._req_id += 1
                self._last_fire = now
                self._cv.notify_all()

    def _print_live_translation(self, translated: str, dst: str):
        target_label = LANG_LABELS.get(dst, dst)
        display_text = translated[:100] + "..." if len(translated) > 100 else translated
        print_live(f"🔁 [live {target_label}] {display_text}")

    def _loop(self):
        last_done_id = 0
        while True:
            with self._lock:
                if not self._running:
                    break
                current_id = self._req_id
                if current_id == last_done_id:
                    self._cv.wait(timeout=0.1)
                    continue
                text, src, dst = self._latest
            try:
                translated = argos_trans.translate(text, from_code=src, to_code=dst)
            except Exception as e:
                translated = f"[translation_error: {e}]"

            with self._lock:
                if current_id < self._req_id:
                    continue
                last_done_id = current_id

            self._print_live_translation(translated, dst)

# ---------- Pair Recognizer (EN + {HI|ES}) ----------
class PairRecognizer:
    def __init__(self, en_model_path: str, other_model_path: str, other_lang_code: str, samplerate: int):
        if other_lang_code not in ("hi", "es"):
            raise ValueError("other_lang_code must be 'hi' or 'es'")
        self.other_lang = other_lang_code

        self.model_en = Model(en_model_path)
        self.model_other = Model(other_model_path)
        
        self.rec_en = KaldiRecognizer(self.model_en, samplerate)
        self.rec_other = KaldiRecognizer(self.model_other, samplerate)
        
        self.rec_en.SetWords(True)
        self.rec_other.SetWords(True)
        self.rec_en.SetPartialWords(True)
        self.rec_other.SetPartialWords(True)

    @staticmethod
    def _parse_result(js: str) -> Tuple[str, float, int]:
        if not js:
            return "", 0.0, 0
        try:
            obj = json.loads(js)
        except json.JSONDecodeError:
            return "", 0.0, 0
        text = (obj.get("text") or "").strip()
        words = obj.get("result") or []
        confidences = [w.get("conf", 0.0) or 0.0 for w in words if w.get("conf")]
        if confidences:
            confidence = sum(confidences) / len(confidences)
            word_count = len([w for w in words if w.get("word")])
        else:
            confidence = 0.0
            word_count = len(text.split())
        return text, confidence, word_count

    def accept(self, b: bytes) -> bool:
        end_en = self.rec_en.AcceptWaveform(b)
        end_ot = self.rec_other.AcceptWaveform(b)
        return bool(end_en or end_ot)

    def final(self) -> Tuple[str, str, float]:
        ten, cen, _ = self._parse_result(self.rec_en.Result())
        tot, cot, _ = self._parse_result(self.rec_other.Result())
        other = self.other_lang

        # If one side empty, take the other
        if not ten and tot:
            return other, tot, cot
        if not tot and ten:
            return "en", ten, cen
        if not ten and not tot:
            return "und", "", 0.0

        # Both present — robust language detection constrained to the pair
        lang_en = detect_language_robust(ten, "en", allowed=["en", other])
        lang_ot = detect_language_robust(tot, other, allowed=["en", other])

        def score(text: str, confidence: float, expected_lang: str, detected_lang: str) -> float:
            if not text:
                return -1.0
            s = confidence
            if detected_lang == expected_lang:
                s += 0.3
            if len(text.split()) >= 2:
                s += 0.2
            return s

        s_en = score(ten, cen, "en", lang_en)
        s_ot = score(tot, cot, other, lang_ot)

        if s_en >= s_ot and s_en >= MIN_CONFIDENCE:
            return "en", ten, cen
        elif s_ot >= MIN_CONFIDENCE:
            return other, tot, cot
        else:
            # Fallback to higher confidence but keep within pair
            return ("en", ten, cen) if cen >= cot else (other, tot, cot)

    def partial_best(self) -> Tuple[str, str]:
        try:
            pen = (json.loads(self.rec_en.PartialResult()).get("partial") or "").strip()
        except:
            pen = ""
        try:
            pot = (json.loads(self.rec_other.PartialResult()).get("partial") or "").strip()
        except:
            pot = ""

        other = self.other_lang

        if not pen and pot:
            return other, pot
        if not pot and pen:
            return "en", pen
        if not pen and not pot:
            return "und", ""

        # Both non-empty → prefer the one whose detected language matches the pair expectation
        lang_pen = detect_language_robust(pen, "en", allowed=["en", other])
        lang_pot = detect_language_robust(pot, other, allowed=["en", other])

        if lang_pen == "en" and lang_pot != other:
            return "en", pen
        elif lang_pot == other and lang_pen != "en":
            return other, pot

        # Tie-break by simple quality: length (weighted by language match)
        q_en = len(pen) * (2 if lang_pen == "en" else 1)
        q_ot = len(pot) * (2 if lang_pot == other else 1)
        return ("en", pen) if q_en >= q_ot else (other, pot)

# ---------- Device Management ----------
def list_devices():
    print("Input devices:")
    try:
        devices = sd.query_devices()
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                default = " (DEFAULT)" if d.get("default_sample_rate") else ""
                print(f"{i:3d}  {d['name']}{default}")
    except Exception as e:
        print(f"{C_RED}Error: Could not list devices: {e}{C_RESET}")

def pick_device(device: Optional[str | int]) -> Optional[int]:
    if device is None:
        return None
    try:
        devices = sd.query_devices()
    except Exception as e:
        print(f"{C_RED}Error: Could not query devices: {e}{C_RESET}")
        return None
    if isinstance(device, int):
        if 0 <= device < len(devices) and devices[device].get("max_input_channels", 0) > 0:
            return device
        else:
            print(f"{C_RED}Error: Invalid device index: {device}{C_RESET}")
            return None
    name = device.lower()
    for i, d in enumerate(devices):
        if name in d["name"].lower() and d.get("max_input_channels", 0) > 0:
            return i
    print(f"{C_RED}Error: Device not found: {device}{C_RESET}")
    return None

def main():
    ap = argparse.ArgumentParser(
        description="Realtime EN<->HI/ES with FIXED language identification"
    )
    ap.add_argument("--mode", choices=["auto-hi-en", "auto-es-en"], default="auto-hi-en",
                    help="Choose language pair to auto-detect and translate between.")
    ap.add_argument("--vosk-en", required=True, help="Path to English Vosk model")
    ap.add_argument("--vosk-hi", help="Path to Hindi Vosk model (required for --mode auto-hi-en)")
    ap.add_argument("--vosk-es", help="Path to Spanish Vosk model (required for --mode auto-es-en)")
    ap.add_argument("--device", default=None, help="Audio device name or index")
    ap.add_argument("--rate", type=int, default=SAMPLE_RATE, help="Sample rate (Hz)")
    ap.add_argument("--block", type=int, default=FRAME_SIZE, help="Audio block size")
    ap.add_argument("--vad-threshold", type=float, default=VAD_THRESHOLD, 
                   help="VAD energy threshold")
    ap.add_argument("--no-vad", action="store_true", help="Disable voice activity detection")
    ap.add_argument("--debounce-ms", type=int, default=150, help="Translation debounce time")
    ap.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE,
                   help="Minimum confidence for final transcripts")
    ap.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    
    args = ap.parse_args()

    if args.list_devices:
        list_devices()
        return

    # Validate model paths
    if not os.path.isdir(args.vosk_en):
        sys.exit(f"Error: English model not found: {args.vosk_en}")
    if args.mode == "auto-hi-en":
        if not args.vosk_hi or not os.path.isdir(args.vosk_hi):
            sys.exit("Error: --vosk-hi must be provided and valid for --mode auto-hi-en")
        required_pairs = [("en","hi"), ("hi","en")]
        other_lang = "hi"
        other_model_path = args.vosk_hi
    else:
        if not args.vosk_es or not os.path.isdir(args.vosk_es):
            sys.exit("Error: --vosk-es must be provided and valid for --mode auto-es-en")
        required_pairs = [("en","es"), ("es","en")]
        other_lang = "es"
        other_model_path = args.vosk_es

    print("Setting up translation...")
    ensure_argos_pairs(required_pairs)

    # Initialize components
    live = AsyncTranslator(debounce_ms=args.debounce_ms, min_chars=3)
    audio_processor = AudioProcessor(args.rate, args.vad_threshold)
    
    q = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"{C_YELLOW}Audio status: {status}{C_RESET}")
        data = indata.tobytes()
        if not args.no_vad:
            has_utterance, processed_data = audio_processor.process_frame(data)
            if has_utterance or audio_processor.in_speech:
                q.put(processed_data)
        else:
            q.put(data)

    dev_id = pick_device(args.device)
    if dev_id is not None:
        sd.default.device = dev_id

    print("Loading speech recognition models...")
    try:
        recs = PairRecognizer(args.vosk_en, other_model_path, other_lang, args.rate)
    except Exception as e:
        sys.exit(f"Error loading models: {e}")

    pair_label = f"{LANG_LABELS['en']}/{LANG_LABELS[other_lang]}"
    print(f"{C_CYAN}🎙️ Speak {pair_label}. I'll live-translate to the other language.{C_RESET}")
    print(f"{C_DIM}Using improved language detection. Ctrl+C to stop.{C_RESET}")

    last_partial_text = ""
    
    try:
        with sd.InputStream(
            samplerate=args.rate,
            channels=1,
            dtype="int16",
            blocksize=args.block,
            callback=audio_callback,
            latency="low"
        ):
            print("Ready! Start speaking...")
            while True:
                try:
                    b = q.get(timeout=0.5)
                except queue.Empty:
                    continue

                # Process partial results for live translation
                recognizer_lang, text_partial = recs.partial_best()
                
                if text_partial and text_partial != last_partial_text:
                    last_partial_text = text_partial
                    detected_lang = detect_language_robust(
                        text_partial,
                        recognizer_lang,
                        allowed=["en", other_lang]
                    )
                    if detected_lang == "en":
                        live.update(text_partial, "en", other_lang)
                    elif detected_lang == other_lang:
                        live.update(text_partial, other_lang, "en")
                    else:
                        # Fallback to recognizer pick
                        if recognizer_lang == "en":
                            live.update(text_partial, "en", other_lang)
                        else:
                            live.update(text_partial, other_lang, "en")

                # Process final results
                if recs.accept(b):
                    src_lang, final_text, confidence = recs.final()
                    
                    if not final_text.strip() or confidence < args.min_confidence:
                        if is_tty():
                            print_live("")
                        continue

                    # Clear live line and print final result
                    if is_tty():
                        sys.stdout.write("\r")
                        sys.stdout.flush()

                    # Determine translation direction
                    if src_lang == "en":
                        dst_lang = other_lang
                    elif src_lang == other_lang:
                        dst_lang = "en"
                    else:
                        continue  # undetermined

                    try:
                        translated = argos_trans.translate(final_text, from_code=src_lang, to_code=dst_lang)
                    except Exception as e:
                        translated = f"[translation_error: {e}]"

                    conf_indicator = "✓" if confidence > 0.8 else "~"
                    conf_color = C_GREEN if confidence > 0.8 else C_YELLOW

                    print(f"{C_BOLD}{LANG_LABELS[src_lang]}{C_RESET} {conf_color}{conf_indicator}{C_RESET}: {final_text}")
                    print(f"{C_GREEN}{LANG_LABELS[dst_lang]}{C_RESET}: {translated}")
                    print(f"{C_DIM}Confidence: {confidence:.2f}, Language: {src_lang}{C_RESET}\n")
                    
                    last_partial_text = ""

    except KeyboardInterrupt:
        print(f"\n{C_DIM}Stopping...{C_RESET}")
    except Exception as e:
        print(f"{C_RED}Unexpected error: {e}{C_RESET}")
        sys.exit(1)
    finally:
        live.stop()
        if is_tty():
            print_live("")
            print()

if __name__ == "__main__":
    main()



# python vosk_chat_gpt3.py \
#   --vosk-en /Users/consultadd/Desktop/My project/translatoradvanced/models/vosk-model-en-us-0.22 \
#   --vosk-es /Users/consultadd/Desktop/My project/translatoradvanced/models/vosk-model-es-0.42 \
#   --rate 16000 --block 4000 --debounce-ms 200  --min-confidence 0.9 --vad-threshold 300 --mode auto-es-en