import numpy as np
import librosa
import warnings
from scipy.signal import correlate

warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# 기본 설정
# =========================
WINDOW_LIST = [0.8, 0.9, 1.0, 1.1, 1.2]


# =========================
# 오디오 로드 + 정규화 + 무음 제거
# =========================
def load_and_preprocess(path, target_sr=48000):
    try:
        audio, _ = librosa.load(path, sr=target_sr, mono=True)
    except Exception:
        return None

    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    threshold = 0.01
    non_silence = np.where(np.abs(audio) > threshold)[0]

    if len(non_silence) == 0:
        return audio

    return audio[non_silence[0]:non_silence[-1] + 1]


# =========================
# 키 추정 (chroma 기반)
# =========================
def detect_key_chroma(audio, sr):
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
    return np.argmax(np.mean(chroma, axis=1))


# =========================
# Cross-correlation 기반 정렬
# =========================
def align_by_crosscorr_with_offset(audio_a, audio_b):
    corr = correlate(audio_a, audio_b, mode="full", method="fft")
    lag = np.argmax(corr) - len(audio_b)

    if lag > 0:
        return audio_a[lag:], audio_b[:len(audio_a) - lag], lag, 0
    else:
        return audio_a[:len(audio_b) + lag], audio_b[-lag:], 0, -lag


# =========================
# Chroma + waveform 혼합 유사도
# =========================
def compute_similarity_optimized(audio_a, audio_b, sr, segment_sec=1.0, th_low=0.6):
    chroma_a = librosa.feature.chroma_cens(y=audio_a, sr=sr, hop_length=512)
    chroma_b = librosa.feature.chroma_cens(y=audio_b, sr=sr, hop_length=512)

    frames_per_sec = sr / 512
    frames_per_seg = int(segment_sec * frames_per_sec)
    sample_per_seg = int(segment_sec * sr)

    min_frames = min(chroma_a.shape[1], chroma_b.shape[1])
    total_segments = min_frames // frames_per_seg

    sims = []

    for i in range(total_segments):
        f_start = i * frames_per_seg
        f_end = (i + 1) * frames_per_seg

        ca = chroma_a[:, f_start:f_end]
        cb = chroma_b[:, f_start:f_end]

        diff = np.mean(np.abs(ca - cb))
        sim = 1.0 - diff / (np.max([np.std(ca), np.std(cb), 1e-6]) + 1e-6)

        if th_low > 0 and sim < th_low:
            s_start = i * sample_per_seg
            s_end = (i + 1) * sample_per_seg

            if s_end > len(audio_a) or s_end > len(audio_b):
                break

            seg_a = audio_a[s_start:s_end]
            seg_b = audio_b[s_start:s_end]

            raw_diff = np.mean(np.abs(seg_a - seg_b))
            raw_sim = np.exp(-raw_diff * 10)

            sim = 0.7 * sim + 0.3 * raw_sim

        sims.append(sim)

    return np.array(sims)


# =========================
# 메인 함수 (외부 연동용)
# =========================
def run_plagiarism_check(path_a, path_b):

    try:
        SR = librosa.get_samplerate(path_a)
    except Exception:
        return 0, [], []

    audio_a = load_and_preprocess(path_a, target_sr=SR)
    audio_b = load_and_preprocess(path_b, target_sr=SR)

    if audio_a is None or audio_b is None:
        return 0, [], []

    # HPSS 분리
    harm_a, perc_a = librosa.effects.hpss(audio_a)
    harm_b, perc_b = librosa.effects.hpss(audio_b)

    mix_a = 0.7 * harm_a + 0.3 * perc_a
    mix_b = 0.7 * harm_b + 0.3 * perc_b

    # Key 정렬
    key_a = detect_key_chroma(mix_a, SR)
    key_b = detect_key_chroma(mix_b, SR)
    semitone_shift = key_a - key_b

    mix_b_shifted = librosa.effects.pitch_shift(
        mix_b, sr=SR, n_steps=semitone_shift
    )

    # 전역 rough similarity로 시작점 탐색
    sim_global = compute_similarity_optimized(
        mix_a, mix_b_shifted, SR, segment_sec=1.0, th_low=-1
    )

    start_idx = 0
    for i, sim in enumerate(sim_global):
        if sim >= 0.75:
            start_idx = i
            break

    start_sample = start_idx * SR

    mix_a_sync = mix_a[start_sample:]
    mix_b_sync = mix_b_shifted[start_sample:]

    # Cross-correlation 정렬
    audio_a_final, audio_b_final, offset_a, offset_b = \
        align_by_crosscorr_with_offset(mix_a_sync, mix_b_sync)

    all_scores = []
    all_matches = []

    # =========================
    # 다중 window 비교
    # =========================
    for segment_sec in WINDOW_LIST:

        sim_profile = compute_similarity_optimized(
            audio_a_final,
            audio_b_final,
            SR,
            segment_sec=segment_sec,
            th_low=0.6
        )

        threshold = 0.7
        matches = []

        for i, sim in enumerate(sim_profile):
            if sim >= threshold:
                seg_samples = int(i * segment_sec * SR)

                start_a = (start_sample + offset_a + seg_samples) / SR
                end_a = start_a + segment_sec

                start_b = (start_sample + offset_b + seg_samples) / SR
                end_b = start_b + segment_sec

                matches.append((start_a, end_a, start_b, end_b, sim))

        if matches:
            score = np.mean([m[4] for m in matches]) * 100
            all_scores.append(score)
            all_matches.extend(matches)

    final_score = np.mean(all_scores) if all_scores else 0

    vec1 = all_matches
    vec2 = []

    return final_score, vec1, vec2
