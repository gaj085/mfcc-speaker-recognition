# SPEAKER RECOGNITION USING MFCC

# OVERVIEW
This project implements an END-TO-END speaker recognition front-end using
MEL-FREQUENCY CEPSTRAL COEFFICIENTS (MFCC).
The MFCC pipeline is built FROM SCRATCH using NumPy and SciPy, providing
a deep understanding of digital signal processing (DSP) concepts.

An interactive Streamlit web application is included to visualize each
stage of audio processing.

# FEATURES
- Upload and analyze WAV audio files
- MFCC pipeline implemented FROM SCRATCH
- Visualization of:
    - Time-domain waveform
    - Full audio FFT (Head Spectrum)
    - Frame-level FFT analysis
    - Power spectrum
    - Mel filter banks
    - Mel spectrogram
    - MFCC coefficients
- Adjustable parameters (frame size, filters, sampling rate, etc.)
- Modular design (separate processing and UI)

# MFCC PIPELINE
    Audio Signal
        ↓
    Pre-emphasis
        ↓
    Framing
        ↓
    Windowing (Hamming)
        ↓
    Fast Fourier Transform (FFT)
        ↓
    Power Spectrum
        ↓
    Mel Filter Bank
        ↓
    Logarithmic Compression
        ↓
    Discrete Cosine Transform (DCT)
        ↓
    MFCC Features
