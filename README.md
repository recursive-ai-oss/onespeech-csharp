# OneSpeech

[Website](https://recursiveai.org/onespeech/) · [Docs](https://recursiveai.org/onespeech/docs/) · [Cookbook](https://recursiveai.org/onespeech/cookbook/)

**Speech recognition for .NET with no native runtime: transcripts with word timings and speaker labels, live captions, and speaker recognition, from Whisper, Qwen3-ASR, Moonshine and other open models running in pure managed code.** Accuracy matches the models' reference implementations; there is no whisper.cpp, ONNX Runtime or Python to ship, so it runs anywhere .NET 10 does, NativeAOT included, and your audio never leaves the machine.

[![NuGet](https://img.shields.io/nuget/v/RecursiveAI.OneSpeech.svg)](https://www.nuget.org/packages/RecursiveAI.OneSpeech)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

```csharp
using OneSpeech;

Transcript transcript = Speech.Transcribe("meeting.m4a");     // models download once, on first use
foreach (Turn turn in transcript.Turns)
    Console.WriteLine($"{turn.Start:mm\\:ss} {turn.Speaker.Id}: {turn.Text}");   // 00:00 speaker-1: ...
File.WriteAllText("meeting.json", transcript.ToJson());        // every word with its time, speaker and language
```

## Same accuracy as the reference implementations

Word error rate on the full LibriSpeech test sets (lower is better), the same audio scored the same way on both sides:

| Model | test-clean | test-other | Reference implementation | test-clean | test-other |
|---|---:|---:|---|---:|---:|
| Whisper large-v3-turbo (the default) | 2.27% | 4.28% | openai-whisper | 2.29% | 4.33% |
| Whisper large-v3-turbo, int8 | 2.29% | 4.48% | faster-whisper, int8 | 2.36% | 4.50% |
| Whisper small | 3.65% | 7.85% | openai-whisper | 3.67% | 7.92% |
| Qwen3-ASR 1.7B | 1.86% | 3.66% | qwen-asr | 1.85% | 3.66% |
| Moonshine streaming-tiny | 4.81% | 12.62% | Hugging Face Transformers | 4.81% | 12.62% |

Every difference is within statistical noise. The speaker-recognition models (CAM++ and ECAPA-TDNN) give the same error rates as their reference implementations too. On one core of a Ryzen 9 7950X3D the live model runs at about three times real time; Whisper large-v3-turbo transcribes at 1.6 to 1.9 times real time on four cores. [Every measurement, with confidence intervals and the known gaps →](docs/results.md)

## Why OneSpeech

- **Nothing native to ship.** Whisper.net wraps whisper.cpp and sherpa-onnx wraps ONNX Runtime, each with native binaries per platform; cloud services send your audio away. OneSpeech is managed code on [OneModel](https://github.com/recursive-ai-oss/onemodel-csharp) and [OneAudio](https://github.com/recursive-ai-oss/oneaudio-csharp).
- **A whole transcript, not just text.** `Transcribe` handles long files, skips silence, times every word, labels who spoke when and tags the language, in one call. A word whose timing failed is null, never invented.
- **Live captions.** `Speech.Listen` turns a stream of audio into text as it is spoken: partial text that updates, final text, the ends of utterances and speaker changes, on one clock.
- **Speaker recognition.** Enroll, identify and verify voices with calibrated thresholds; enrollments stay in process memory.
- **Models you can audit.** Each model is pinned to a publisher revision and checked by SHA-256, with its licence in `ModelInfo`. Defaults are under permissive licences (MIT, Apache-2.0, BSD); models under other terms load only when you name them.

## Install

```
dotnet add package RecursiveAI.OneSpeech
dotnet add package RecursiveAI.OneSpeech.Media    # optional: video and other containers in, SRT/WebVTT/ASS/TTML out
dotnet tool install -g RecursiveAI.OneSpeech.Cli  # optional: the onespeech command-line tool
```

Models download into a per-user cache on first use, and the default pipeline needs several GB; `Speech.PrefetchAsync` fetches them ahead of time and model packages bundle them for offline apps ([downloads](docs/model-downloads.md)). Speaker embeddings are biometric data: get consent before enrolling or identifying anyone ([privacy](docs/guide.md#privacy-and-consent)).

## Where to go

- **Using it:** [the guide](docs/guide.md) (transcribing, streaming, alignment, live sessions, speaker recognition, overlapping speech, biasing, packages and the models behind each role), then [long files](docs/long-files.md), [word timing](docs/word-timing.md), [diarization](docs/diarization.md), [live sessions](docs/live-sessions.md), [speaker recognition](docs/speaker-recognition.md), [biasing](docs/biasing.md), [custom models](docs/custom-models.md), [model cache](docs/models.md), [transcript JSON](docs/transcript-json.md), [containers and captions](docs/media.md), [the CLI](docs/cli-and-model-packages.md).
- **Coming from another library:** [Whisper.net](docs/migration/whisper-net.md), [sherpa-onnx](docs/migration/sherpa-onnx.md), [Azure Speech SDK](docs/migration/azure-speech.md), [WhisperX](docs/migration/whisperx.md).
- **Evidence:** [measured results and limits](docs/results.md).
- **What changed:** [CHANGELOG.md](CHANGELOG.md).
- **Building from source:** [docs/building.md](docs/building.md).

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Copyright (c) Recursive AI, LLC. Model weights keep their publishers' licences; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). OneSpeech is unaffiliated with other products or companies named OneSpeech.
