"""Run the AeroNoise AI prototype on an audio file without annotations."""

import argparse
from pathlib import Path

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.448-v2"
# Rounded validation threshold from the saved research notebook.
THRESHOLD = 0.015717
WINDOW_SECONDS = 5
AIRCRAFT_LABELS = {
    "Aircraft",
    "Aircraft engine",
    "Fixed-wing aircraft, airplane",
    "Jet engine",
    "Helicopter",
}


def merge_intervals(windows, threshold):
    """Merge adjacent positive windows, keeping the real end of the file."""
    intervals = []
    for start, end, score in windows:
        if score < threshold:
            continue
        if intervals and intervals[-1][1] == start:
            intervals[-1] = (intervals[-1][0], end)
        else:
            intervals.append((start, end))
    return intervals


def analyze_audio(path):
    """Return duration and (start, end, AST score) for every audio window."""
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = ASTForAudioClassification.from_pretrained(MODEL_ID)
    model = model.to(device).eval()
    target_sr = extractor.sampling_rate
    aircraft_ids = [
        int(idx)
        for idx, label in model.config.id2label.items()
        if label in AIRCRAFT_LABELS
    ]
    if len(aircraft_ids) != len(AIRCRAFT_LABELS):
        raise ValueError(
            "В конфигурации модели отсутствуют авиационные классы."
        )

    windows = []
    with sf.SoundFile(path) as audio:
        source_sr = audio.samplerate
        duration = len(audio) / source_sr
        if duration == 0:
            raise ValueError("Аудиофайл пуст.")
        frames = WINDOW_SECONDS * source_sr
        target_length = WINDOW_SECONDS * target_sr

        with torch.inference_mode():
            for offset in range(0, len(audio), frames):
                samples = audio.read(
                    frames=frames, dtype="float32", always_2d=True
                )
                end = (offset + len(samples)) / source_sr
                waveform = samples.mean(axis=1)
                if source_sr != target_sr:
                    waveform = librosa.resample(
                        waveform, orig_sr=source_sr, target_sr=target_sr
                    )
                if not np.isfinite(waveform).all():
                    raise ValueError("Аудио содержит некорректные значения.")

                # Pad the last short window but do not count padding as time.
                waveform = np.pad(
                    waveform, (0, max(0, target_length - len(waveform)))
                )[:target_length]
                peak = float(np.max(np.abs(waveform)))
                if peak > 0:
                    waveform = waveform * (0.95 / peak)

                features = extractor(
                    waveform.astype(np.float32),
                    sampling_rate=target_sr,
                    return_tensors="pt",
                ).to(device)
                scores = model(**features).logits.sigmoid()[0]
                score = float(scores[aircraft_ids].max().cpu())
                windows.append((offset / source_sr, end, score))

    return duration, windows


def main():
    """Print window predictions and detected intervals for a chosen file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Путь к WAV-файлу")
    parser.add_argument(
        "--threshold", type=float, default=THRESHOLD,
        help="Порог скора AST (по умолчанию из исследования)",
    )
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error(f"Файл не найден: {args.audio}")
    if not 0 <= args.threshold <= 1:
        parser.error("Порог должен быть от 0 до 1.")

    duration, windows = analyze_audio(args.audio)
    intervals = merge_intervals(windows, args.threshold)
    detected_seconds = sum(end - start for start, end in intervals)

    print(f"Файл: {args.audio}")
    print(f"Порог: {args.threshold:.6f}")
    print("\nОкно (с)       Скор AST    Предсказание")
    for start, end, score in windows:
        label = "Авиация" if score >= args.threshold else "Фон"
        print(f"{start:7.2f}–{end:7.2f}   {score:.6f}    {label}")

    print("\nОбнаруженные интервалы (с):")
    for start, end in intervals:
        print(f"{start:.2f}–{end:.2f}")
    if not intervals:
        print("Не обнаружены.")
    print(f"Длительность записи: {duration:.2f} с")
    print(f"Доля записи по предсказаниям: {detected_seconds / duration:.1%}")
    print("Скор AST не является вероятностью; доля не измеряет децибелы.")


if __name__ == "__main__":
    main()
