# OneSpeech

**Speech recognition for .NET with no native runtime: transcripts with word timings and speaker labels, live captions, and speaker recognition, from Whisper, Qwen3-ASR, Moonshine and other open models running in pure managed code.** Accuracy matches the models' reference implementations (Whisper large-v3-turbo: 2.27% word error rate on LibriSpeech test-clean, against openai-whisper's 2.29%). There is no whisper.cpp, ONNX Runtime or Python to ship, so it runs anywhere .NET 10 does, NativeAOT included, and your audio never leaves the machine. Unaffiliated with other products or companies named OneSpeech.

```
dotnet add package RecursiveAI.OneSpeech
```

```csharp
using OneSpeech;

Transcript transcript = Speech.Transcribe("meeting.m4a");     // models download once, on first use
foreach (Turn turn in transcript.Turns)
    Console.WriteLine($"{turn.Start:mm\\:ss} {turn.Speaker.Id}: {turn.Text}");   // 00:00 speaker-1: ...
File.WriteAllText("meeting.json", transcript.ToJson());        // every word with its time, speaker and language
```

- **A whole transcript:** long files, silence skipped, every word timed, who spoke when and the language, in one call.
- **Live captions:** `Speech.Listen` turns streamed audio into partial and final text, endpoints and speaker turns.
- **Speaker recognition:** enroll, identify and verify voices. Speaker embeddings are biometric data: get consent first.
- **Models you can audit:** pinned publisher revisions checked by SHA-256, with licences in `ModelInfo`.

Models download into a per-user cache on first use (several GB for the default pipeline); `Speech.PrefetchAsync` fetches them ahead of time. `RecursiveAI.OneSpeech.Media` adds video and other container input and subtitle output, and `dotnet tool install -g RecursiveAI.OneSpeech.Cli` installs the `onespeech` command.

See the [README](https://github.com/recursive-ai-oss/onespeech-csharp#readme), the [guide](https://github.com/recursive-ai-oss/onespeech-csharp/blob/main/docs/guide.md) and the [measured results and limits](https://github.com/recursive-ai-oss/onespeech-csharp/blob/main/docs/results.md). Licensed under MIT OR Apache-2.0; model weights keep their publishers' licences ([third-party notices](https://github.com/recursive-ai-oss/onespeech-csharp/blob/main/THIRD-PARTY-NOTICES.md)).
