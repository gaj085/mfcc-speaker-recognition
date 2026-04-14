import numpy as np
from scipy.fftpack import dct
from scipy.signal import get_window
import librosa


class MFCCProcessor:
    def __init__(self, sample_rate=16000, frame_size=0.025, frame_stride=0.01,
                 num_filters=40, num_ceps=13, low_freq=0, high_freq=None):
        """
        Initialize MFCC processor with parameters
        """
        self.sample_rate = sample_rate
        # Convert seconds to samples
        self.frame_size = int(sample_rate * frame_size)
        self.frame_stride = int(sample_rate * frame_stride)
        self.num_filters = num_filters
        self.num_ceps = num_ceps
        self.low_freq = low_freq
        self.high_freq = high_freq if high_freq else sample_rate // 2
        self.mel_filters = None

    def pre_emphasis(self, signal, alpha=0.97):
        """Apply pre-emphasis to amplify high frequencies"""
        return np.append(signal[0], signal[1:] - alpha * signal[:-1])

    def frame_signal(self, signal):
        """Split signal into overlapping frames"""
        signal_length = len(signal)
        frame_size = self.frame_size

        # Calculate number of frames
        num_frames = int(
            np.ceil(float(np.abs(signal_length - frame_size)) / self.frame_stride))

        # Pad signal to ensure all frames have equal number of samples
        pad_signal_length = num_frames * self.frame_stride + frame_size
        pad_signal = np.pad(
            signal, (0, pad_signal_length - signal_length), 'constant')

        # Create frames
        indices = np.tile(np.arange(0, frame_size), (num_frames, 1)) + \
            np.tile(np.arange(0, num_frames * self.frame_stride,
                    self.frame_stride), (frame_size, 1)).T
        frames = pad_signal[indices.astype(np.int32, copy=False)]

        return frames

    def apply_window(self, frames):
        """Apply Hamming window to frames"""
        window = get_window('hamming', self.frame_size)
        return frames * window

    def compute_power_spectrum(self, frames):
        """Compute power spectrum using FFT"""
        NFFT = 512
        mag_frames = np.absolute(np.fft.rfft(frames, NFFT))
        pow_frames = ((1.0 / NFFT) * (mag_frames ** 2))
        return pow_frames

    def get_mel_filters(self):
        """Create Mel filter bank"""
        NFFT = 512
        low_mel = self.hz2mel(self.low_freq)
        high_mel = self.hz2mel(self.high_freq)

        # Create equally spaced points in Mel scale
        mel_points = np.linspace(low_mel, high_mel, self.num_filters + 2)
        hz_points = self.mel2hz(mel_points)

        # Convert to bin numbers
        bin = np.floor((NFFT + 1) * hz_points / self.sample_rate)

        # Create filters
        fbank = np.zeros((self.num_filters, int(np.floor(NFFT / 2 + 1))))

        for m in range(1, self.num_filters + 1):
            f_m_minus = int(bin[m - 1])   # left
            f_m = int(bin[m])             # center
            f_m_plus = int(bin[m + 1])   # right

            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])

        self.mel_filters = fbank
        return fbank

    def apply_mel_filters(self, pow_frames):
        """Apply Mel filter bank to power spectrum"""
        if self.mel_filters is None:
            self.get_mel_filters()
        return np.dot(pow_frames, self.mel_filters.T)

    def compute_mfcc(self, signal):
        """Compute MFCC features from raw audio signal"""
        # Pre-emphasis
        emphasized_signal = self.pre_emphasis(signal)

        # Framing
        frames = self.frame_signal(emphasized_signal)

        # Windowing
        frames = self.apply_window(frames)

        # Power spectrum
        pow_frames = self.compute_power_spectrum(frames)

        # Mel filter bank
        filter_banks = self.apply_mel_filters(pow_frames)

        # Logarithmic compression
        # Add small value to avoid log(0)
        log_filter_banks = np.log(filter_banks + 1e-10)

        # DCT to get MFCCs
        mfcc = dct(log_filter_banks, type=2, axis=1, norm='ortho')[
            :, 1:(self.num_ceps + 1)]

        return mfcc, pow_frames, filter_banks

    @staticmethod
    def hz2mel(hz):
        """Convert Hertz to Mels"""
        return 2595 * np.log10(1 + hz / 700.0)

    @staticmethod
    def mel2hz(mel):
        """Convert Mels to Hertz"""
        return 700 * (10 ** (mel / 2595.0) - 1)
