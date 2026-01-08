# 🌍 Live Language Translator

**Real-time bidirectional voice translation system with intelligent speech detection and natural-sounding text-to-speech.**

## 📖 Project Description

A production-grade real-time language translation system that enables seamless bilingual conversations between English and Spanish speakers. The system listens to your voice, automatically detects the language, translates it to the target language, and speaks the translation back with natural-sounding voice synthesis.

### ✨ Key Features

- **🎤 Intelligent Voice Activity Detection (VAD)**: Advanced speech detection with adaptive thresholds based on background noise calibration
- **🔄 Bidirectional Translation**: Automatic language detection between English ↔ Spanish
- **⚡ Hybrid Translation Engine**: 
  - Primary: Local Argos Translate for ultra-fast translation (~100ms)
  - Fallback: OpenAI GPT-3.5 for complex phrases and reliability
- **🗣️ Natural Text-to-Speech**: ElevenLabs TTS with multilingual voice support
- **🎯 Acoustic Echo Cancellation**: Channel-level audio stream isolation prevents feedback loops
- **📊 Adaptive Speech Detection**: Self-calibrating thresholds adjust to ambient noise levels
- **⏱️ Smart End-of-Speech Detection**: 
  - Quick end (1.2s) for short phrases
  - Extended patience (2.5s) for long speeches
  - Maximum recording time (20s) with graceful handling

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     USER SPEAKS                              │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  AUDIO CAPTURE & PROCESSING                                  │
│  ├─ Microphone Input (44.1kHz, Mono)                        │
│  ├─ Background Noise Calibration (1s)                       │
│  ├─ Adaptive Threshold Calculation                          │
│  └─ Real-time RMS Energy Analysis                           │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  VOICE ACTIVITY DETECTION (VAD)                              │
│  ├─ Speech Start Detection (RMS > threshold)                │
│  ├─ Continuous Speech Tracking                              │
│  ├─ Silence Pattern Analysis (rolling 1s window)            │
│  └─ Smart End-of-Speech Detection                           │
│      • Quick End: 1.2s silence → short phrase               │
│      • Normal End: 2.5s silence → long speech               │
│      • Max Duration: 20s automatic cutoff                   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  SPEECH-TO-TEXT (STT)                                        │
│  ├─ Parallel Recognition (Google Speech API)                │
│  │   ├─ English (en-US)                                     │
│  │   └─ Spanish (es-ES)                                     │
│  └─ Best Match Selection (longest transcription)            │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  LANGUAGE DETECTION & TRANSLATION                            │
│  ├─ Primary: Argos Translate (Local, ~100ms)                │
│  │   ├─ English → Spanish                                   │
│  │   └─ Spanish → English                                   │
│  └─ Fallback: OpenAI GPT-3.5 (Cloud, ~1-2s)                │
│      └─ Used when Argos fails or for complex phrases        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  TEXT-TO-SPEECH (TTS)                                        │
│  ├─ ElevenLabs Turbo v2 Model                               │
│  ├─ Multilingual Voice Synthesis                            │
│  ├─ Optimized for Low Latency                               │
│  │   • Stability: 0.3 (faster generation)                   │
│  │   • Similarity Boost: 0.3                                │
│  │   • Speaker Boost: Disabled                              │
│  └─ Audio Streaming & Playback                              │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              TRANSLATED AUDIO OUTPUT                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Technical Highlights

### 1. **Adaptive Speech Detection Algorithm**
```python
# Background noise calibration (1 second)
avg_background = np.mean(background_rms)
adaptive_speech_threshold = max(SPEECH_THRESHOLD, avg_background * 1.8)
adaptive_silence_threshold = max(SILENCE_THRESHOLD, avg_background * 1.1)
```
- Automatically adjusts to different acoustic environments
- Reduces false positives in noisy settings
- Improves detection in quiet environments

### 2. **Multi-Stage End-of-Speech Detection**
- **Rolling Window Analysis**: Tracks last 1 second (20 chunks) of audio
- **Pattern Matching**: Detects sustained silence patterns
- **Context-Aware Timeouts**: 
  - Quick response for short phrases
  - Extended patience for long speeches
  - Prevents premature cutoff during natural pauses

### 3. **Hybrid Translation Strategy**
- **Local-First Approach**: Argos Translate eliminates network latency
- **Intelligent Fallback**: OpenAI API handles edge cases
- **Error Resilience**: Graceful degradation ensures service continuity

### 4. **Audio Stream Isolation**
- Explicit input/output channel separation
- Prevents acoustic feedback loops
- Enables clean bidirectional communication

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- Microphone and speakers/headphones
- Internet connection (for OpenAI fallback and Google Speech API)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/live-language-translator.git
cd live-language-translator
```

### Step 2: Install Dependencies
```bash
pip install openai speechrecognition numpy sounddevice termcolor elevenlabs argostranslate
```

### Step 3: Install Argos Translate Language Packages
```bash
# The script will automatically download the en-es package on first run
# Or manually install:
argospm install translate-en_es
```

### Step 4: Configure API Keys
Edit the script and add your API keys:
```python
OPENAI_API_KEY = "your-openai-api-key-here"
ELEVENLABS_API_KEY = "your-elevenlabs-api-key-here"
```

**Get Your API Keys:**
- OpenAI: https://platform.openai.com/api-keys
- ElevenLabs: https://elevenlabs.io/app/settings/api-keys

---

## 📊 Usage

### Basic Usage
```bash
python translator.py
```

### Expected Output
```
--- Voice Translator with Argos + ElevenLabs TTS ---
Automatic language detection (English <-> Spanish)
🚀 LOCAL TRANSLATION: Argos Translate for faster response!
Quick end: 1.2s | Normal end: 2.5s | Max: 20s
Local translation + OpenAI fallback for reliability!
--------------------------------------------------
[MIC] Calibrating microphone...
[MIC] Background: 125.3, Speech threshold: 225.5
[MIC] Listening... 0.0s
[MIC] Speech detected!
[MIC] End of speech detected after 3.2s
[INPUT] You said: Hello, how are you today?
[ARGOS] Detected English -> Spanish
[ARGOS] Translation completed!
[OUTPUT] Translation: Hola, ¿cómo estás hoy?
[TTS] Generating speech...
[TTS] Playing audio...
[TTS] Audio playback completed!
--------------------------------------------------
```

### Speaking Tips
- **Short Phrases**: Speak naturally, the system detects 1.2s pauses
- **Long Sentences**: System waits 2.5s to ensure complete thought
- **Background Noise**: Speak clearly; system adapts to ambient levels
- **Natural Pauses**: You can pause mid-sentence without triggering cutoff

---

## ⚙️ Configuration

### Audio Settings
```python
SAMPLE_RATE = 44100           # Audio sample rate (Hz)
CHANNELS = 1                  # Mono audio
SPEECH_THRESHOLD = 450        # RMS level to detect speech start
SILENCE_THRESHOLD = 450       # RMS level to detect silence
MIN_RECORDING_TIME = 2.0      # Minimum recording duration (seconds)
MAX_RECORDING_TIME = 20.0     # Maximum recording duration (seconds)
QUICK_END_TIME = 1.2         # Quick end for short phrases
END_OF_SPEECH_TIME = 2.5     # Extended patience for long speech
```

### Speech Recognition Settings
```python
r.energy_threshold = 400              # Base energy threshold
r.dynamic_energy_threshold = True     # Enable adaptive thresholding
r.pause_threshold = 1.4               # Pause detection sensitivity
r.non_speaking_duration = 1.0         # Minimum silence duration
```

### TTS Settings
```python
model_id = "eleven_turbo_v2"          # Fast TTS model
voice_settings = {
    "stability": 0.3,                 # Lower = faster generation
    "similarity_boost": 0.3,          # Lower = faster generation
    "style": 0.0,
    "use_speaker_boost": False        # Disabled for speed
}
```
