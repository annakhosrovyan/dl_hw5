import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from preprocessing import Preprocessing
from config import config


class DataLoaderWithTake:
    def __init__(self, loader):
        self._loader = loader
    def __iter__(self):
        return iter(self._loader)
    def __len__(self):
        return len(self._loader)
    def take(self, n):
        count = 0
        for batch in self._loader:
            yield batch
            count += 1
            if count >= n:
                break
    def __getattr__(self, name):
        return getattr(self._loader, name)


class SpeechCommandsDataset(Dataset):
    def __init__(
        self,
        files,
        label_for_path,
        sample_rate,
        input_len,
        feature_transform: torch.nn.Module
    ):
        self.files = files
        self.label_for_path = label_for_path
        self.sample_rate = int(sample_rate)
        self.input_len = int(input_len)
        self.feature_transform = feature_transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        waveform, sr = torchaudio.load(path)
        if sr != self.sample_rate:
            resample = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resample(waveform)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        else:
            waveform = waveform
        length = waveform.shape[-1]
        if length < self.input_len:
            pad = self.input_len - length
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        elif length > self.input_len:
            waveform = waveform[..., : self.input_len]
        features = self.feature_transform(waveform)
        if features.dim() == 2:
            features = features.unsqueeze(0)
        label = self.label_for_path(path)
        return features.float(), int(label)


class FeatureMappings:
    def __init__(self, preprocessing=None):
        self.preprocessing = preprocessing
        self.sample_rate = int(config['sample_rate'])
        feature_cfg = config['feature']
        window_size_ms = float(feature_cfg['window_size_ms'])
        self.frame_length = int(self.sample_rate * window_size_ms)
        frame_step = float(feature_cfg['window_stride'])
        self.frame_step = int(self.sample_rate * frame_step)
        if self.frame_step != int(self.sample_rate * frame_step):
            raise ValueError('frame step must be integer')
        self.fft_length = int(feature_cfg['fft_length'])
        self.lower_edge_hertz = float(feature_cfg['mfcc_lower_edge_hertz'])
        self.upper_edge_hertz = float(feature_cfg['mfcc_upper_edge_hertz'])
        self.num_mel_bins = int(feature_cfg['mfcc_num_mel_bins'])
        self.linear_to_mel_weight_matrix = self.get_linear_to_mel_weight_matrix()
        self._mel_scale = torchaudio.transforms.MelScale(
            n_mels=self.num_mel_bins,
            sample_rate=self.sample_rate,
            f_min=self.lower_edge_hertz,
            f_max=self.upper_edge_hertz,
            n_stft=int(self.fft_length // 2 + 1),
            mel_scale='htk',
            norm=None
        )

    def _make_feature_transform(self):
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.fft_length,
            hop_length=self.frame_step,
            win_length=self.frame_length,
            f_min=self.lower_edge_hertz,
            f_max=self.upper_edge_hertz,
            n_mels=self.num_mel_bins,
            center=True,
            power=2.0,
            norm=None,
            mel_scale='htk'
        )
        to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)
        return torch.nn.Sequential(mel, to_db)

    def get_linear_to_mel_weight_matrix(self):
        n_freqs = int(self.fft_length // 2 + 1)
        mel = torchaudio.transforms.MelScale(
            n_mels=self.num_mel_bins,
            sample_rate=self.sample_rate,
            f_min=self.lower_edge_hertz,
            f_max=self.upper_edge_hertz,
            n_stft=n_freqs,
            mel_scale='htk',
            norm=None
        )
        eye = torch.eye(n_freqs).unsqueeze(0)
        fb = mel(eye).squeeze(0).t()
        return fb

    def get_stft(self, audio):
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        spec = torchaudio.transforms.Spectrogram(
            n_fft=self.fft_length,
            hop_length=self.frame_step,
            win_length=self.frame_length,
            power=2.0,
            center=True
        )
        return spec(audio)

    def stft_to_log_mel_spectrogram(self, stft):
        if stft.dim() == 3:
            stft = stft.squeeze(0)
        if stft.dim() == 1:
            stft = stft.unsqueeze(1)
        if self.linear_to_mel_weight_matrix is not None:
            mel = torch.matmul(self.linear_to_mel_weight_matrix.t(), stft)
        else:
            mel = self._mel_scale(stft)
        mel = torch.clamp(mel, min=1e-10)
        log_mel = 10.0 * torch.log10(mel)
        return log_mel.unsqueeze(0)

    def map_input_to_mfcc(self, audio, label):
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        mfcc = torchaudio.transforms.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=self.num_mel_bins,
            melkwargs={
                'n_fft': self.fft_length,
                'hop_length': self.frame_step,
                'win_length': self.frame_length,
                'f_min': self.lower_edge_hertz,
                'f_max': self.upper_edge_hertz,
                'n_mels': self.num_mel_bins,
                'mel_scale': 'htk',
                'center': True,
                'power': 2.0,
                'norm': None
            }
        )
        feats = mfcc(audio)
        return [feats, label]

    def create_features(self, preprocessing):
        self.preprocessing = preprocessing
        return self.create_iterators()

    def create_iterators(self):
        train_files, val_files, test_files = self.preprocessing.create_file_lists()
        feature_transform = self._make_feature_transform()
        batch_size = int(config['train_params']['batch_size'])
        train_ds = SpeechCommandsDataset(
            files=train_files,
            label_for_path=self.preprocessing.get_label,
            sample_rate=self.sample_rate,
            input_len=int(config['input_len']),
            feature_transform=feature_transform
        )
        val_ds = SpeechCommandsDataset(
            files=val_files,
            label_for_path=self.preprocessing.get_label,
            sample_rate=self.sample_rate,
            input_len=int(config['input_len']),
            feature_transform=feature_transform
        )
        test_ds = SpeechCommandsDataset(
            files=test_files,
            label_for_path=self.preprocessing.get_label,
            sample_rate=self.sample_rate,
            input_len=int(config['input_len']),
            feature_transform=feature_transform
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        return DataLoaderWithTake(train_loader), DataLoaderWithTake(val_loader), DataLoaderWithTake(test_loader)