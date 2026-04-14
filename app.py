import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import time
from datetime import datetime
from mfcc_processor import MFCCProcessor

# Set page config
st.set_page_config(
    page_title="Speaker Recognition - MFCC Feature Extraction",
    page_icon="🎙️",
    layout="wide"
)

# Sidebar with student info
st.sidebar.title("DSP PROJECT")
st.sidebar.info("Submitted by: Gajendra Verma\nScholar No: 2311401211")

# Generate unique timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
st.sidebar.write(f"Execution ID: {timestamp}")

# Main app title
st.title("Automatic Speaker Recognition using MFCC Feature Extraction")
st.markdown("""
This application demonstrates the MFCC feature extraction pipeline for speaker recognition.
Upload an audio file to visualize the processing steps.
""")

# File upload
uploaded_file = st.file_uploader("Upload a WAV audio file", type=["wav"])
if uploaded_file is None:
    # Use default file if none uploaded
    st.warning(
        "Using sample audio file. Please upload your own file for analysis.")
    audio_file = "data/test_input.wav"
else:
    audio_file = uploaded_file

# Parameters
st.sidebar.header("Processing Parameters")
sample_rate = st.sidebar.selectbox(
    "Sample Rate", [8000, 16000, 22050, 44100], index=1)
frame_size = st.sidebar.slider("Frame Size (ms)", 10, 50, 25)
frame_stride = st.sidebar.slider("Frame Stride (ms)", 5, 20, 10)
num_filters = st.sidebar.slider("Number of Mel Filters", 20, 60, 40)
num_ceps = st.sidebar.slider("Number of MFCC Coefficients", 5, 20, 13)
selected_frame = st.sidebar.slider("Frame to display FFT", 0, 100, 0)

# Initialize MFCC processor
mfcc_processor = MFCCProcessor(
    sample_rate=sample_rate,
    frame_size=frame_size/1000,  # convert to seconds
    frame_stride=frame_stride/1000,
    num_filters=num_filters,
    num_ceps=num_ceps
)
# Load audio file
try:
    signal, sr = librosa.load(audio_file, sr=sample_rate)
    duration = len(signal) / sr

    st.success(
        f"Successfully loaded audio file. Duration: {duration:.2f} seconds")

    # Display waveform
    st.header("1. Time Domain Signal")
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(signal, sr=sr, ax=ax)
    ax.set_title("Waveform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    st.pyplot(fig)

    # ===== NEW: Head Spectrum (Full Audio FFT) =====
    st.header("2. Head Spectrum (Full Audio FFT)")
    # Compute FFT of entire signal
    N = len(signal)
    fft_full = np.fft.rfft(signal)
    magnitude_full = np.abs(fft_full)
    freq_full = np.fft.rfftfreq(N, d=1/sr)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(freq_full, magnitude_full)
    ax.set_title("Head Spectrum (Full Audio Frequency Response)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (log scale)")
    ax.set_xlim(0, 5000)  # Focus on 0-5kHz range
    ax.grid(True)
    st.pyplot(fig)

    # Process MFCC
    with st.spinner("Processing MFCC features..."):
        mfcc, pow_frames, filter_banks = mfcc_processor.compute_mfcc(signal)

        # Display FFT of selected frame
        st.header("3. FFT Analysis")

        # Get the selected frame
        frames = mfcc_processor.frame_signal(
            mfcc_processor.pre_emphasis(signal))
        windowed_frame = mfcc_processor.apply_window(frames)[selected_frame]

        # Compute FFT
        NFFT = 512
        fft_frame = np.fft.rfft(windowed_frame, NFFT)
        magnitude = np.abs(fft_frame)
        frequency = np.linspace(0, sr/2, len(magnitude))

        # Plot time domain frame
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
        time_axis = np.arange(len(windowed_frame)) / sr * 1000  # in ms
        ax1.plot(time_axis, windowed_frame)
        ax1.set_title(f"Frame {selected_frame} (Time Domain)")
        ax1.set_xlabel("Time (ms)")
        ax1.set_ylabel("Amplitude")

        # Plot frequency domain
        ax2.plot(frequency, magnitude)
        ax2.set_title(f"Frame {selected_frame} (Frequency Domain)")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Magnitude")
        ax2.set_xlim(0, 5000)  # Show up to 5kHz
        plt.tight_layout()
        st.pyplot(fig)

        # Display power spectrum
        st.header("4. Power Spectrum")
        fig, ax = plt.subplots(figsize=(10, 4))
        librosa.display.specshow(
            pow_frames.T,
            sr=sr,
            x_axis='time',
            y_axis='linear',
            hop_length=mfcc_processor.frame_stride,
            ax=ax
        )
        ax.set_title("Power Spectrum")
        st.pyplot(fig)

        # Display Mel filter bank
        st.header("5. Mel Filter Bank")
        fig, ax = plt.subplots(figsize=(10, 4))
        librosa.display.specshow(
            mfcc_processor.mel_filters,
            sr=sr,
            x_axis='linear',
            y_axis='mel',
            hop_length=mfcc_processor.frame_stride,
            ax=ax
        )
        ax.set_title("Mel Filter Bank")
        st.pyplot(fig)

        # Display Mel spectrogram
        st.header("6. Mel Spectrogram")
        fig, ax = plt.subplots(figsize=(10, 4))
        librosa.display.specshow(
            filter_banks.T,
            sr=sr,
            x_axis='time',
            y_axis='mel',
            hop_length=mfcc_processor.frame_stride,
            ax=ax
        )
        ax.set_title("Mel Spectrogram")
        st.pyplot(fig)

        # Display MFCCs
        st.header("7. MFCC Features")
        fig, ax = plt.subplots(figsize=(10, 4))
        librosa.display.specshow(
            mfcc.T,
            sr=sr,
            x_axis='time',
            hop_length=mfcc_processor.frame_stride,
            ax=ax
        )
        ax.set_title("MFCC Coefficients")
        st.pyplot(fig)

        # Display feature statistics
        st.header("Feature Statistics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Number of Frames", mfcc.shape[0])
        col2.metric("Number of Coefficients", mfcc.shape[1])
        col3.metric("Frame Duration (ms)", frame_size)

except Exception as e:
    st.error(f"Error processing audio file: {str(e)}")
