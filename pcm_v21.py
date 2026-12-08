"""Immutable sample-indexed PCM chunks and bounded byte-stream framing."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import BinaryIO, Iterator

import numpy as np


def _immutable_bytes_backed(value: np.ndarray) -> bool:
    backing = value
    while True:
        if isinstance(backing, np.ndarray):
            if backing.flags.writeable:
                return False
            backing = backing.base
        elif isinstance(backing, memoryview):
            if not backing.readonly:
                return False
            backing = backing.obj
        else:
            return isinstance(backing, bytes)
        if backing is None:
            return False


@dataclass(frozen=True)
class CoverageSpan:
    start_sample: int
    end_sample: int
    status: str = "observed"
    basis: str = "decoded_samples"

    def __post_init__(self):
        if type(self.start_sample) is not int or type(self.end_sample) is not int:
            raise ValueError("coverage sample coordinates must be integers")
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise ValueError("coverage must be a nonempty half-open sample interval")
        if self.status not in ("observed", "gap", "unknown"):
            raise ValueError("invalid coverage status")
        if not isinstance(self.basis, str) or not self.basis:
            raise ValueError("coverage basis is required")


@dataclass(frozen=True)
class PCMChunk:
    samples: np.ndarray
    sample_rate: int
    start_sample: int
    coverage: CoverageSpan | None = None
    source_pts: Fraction | None = None
    source_time_base: Fraction | None = None
    stream_id: str | None = None

    def __post_init__(self):
        if type(self.sample_rate) is not int or not 1 <= self.sample_rate <= 768000:
            raise ValueError("sample_rate must be a positive integer")
        if type(self.start_sample) is not int or self.start_sample < 0:
            raise ValueError("start_sample must be a nonnegative integer")
        value = np.asarray(self.samples)
        if value.ndim != 2 or not value.shape[0] or not 1 <= value.shape[1] <= 64:
            raise ValueError("PCM chunks must be nonempty frames-by-channels arrays")
        if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError("PCM samples must be finite real numeric values")
        if value.flags.c_contiguous and _immutable_bytes_backed(value):
            owned = value
        else:
            payload = value.tobytes(order="C")
            owned = np.frombuffer(payload, dtype=value.dtype).reshape(value.shape)
        object.__setattr__(self, "samples", owned)
        span = self.coverage
        if span is None:
            span = CoverageSpan(self.start_sample, self.start_sample + len(owned))
            object.__setattr__(self, "coverage", span)
        if (span.start_sample, span.end_sample) != (self.start_sample, self.start_sample + len(owned)):
            raise ValueError("coverage must exactly describe this PCM chunk")
        if span.status!="observed":
            raise ValueError("PCM samples require observed coverage; gaps must be separate spans")
        if self.source_pts is not None and not isinstance(self.source_pts, Fraction):
            raise ValueError("source_pts must be an exact Fraction or unknown")
        if self.source_time_base is not None and (
            not isinstance(self.source_time_base, Fraction) or self.source_time_base <= 0
        ):
            raise ValueError("source_time_base must be a positive Fraction or unknown")
        if (self.source_pts is None) != (self.source_time_base is None):
            raise ValueError("source PTS and time base must be supplied together")
        if self.stream_id is not None and (not isinstance(self.stream_id,str) or not self.stream_id):
            raise ValueError("stream_id must be a nonempty string or unknown")

    @property
    def end_sample(self) -> int:
        return self.start_sample + len(self.samples)

    def relative_time(self, sample: int) -> Fraction:
        if type(sample) is not int or not self.start_sample <= sample <= self.end_sample:
            raise ValueError("sample is outside this chunk boundary")
        return Fraction(sample, self.sample_rate)


def iter_float32_pcm(
    stream: BinaryIO,
    sample_rate: int,
    channels: int,
    *,
    chunk_frames: int = 8192,
    max_frames: int,
    start_sample: int = 0,
    stream_id: str | None = None,
) -> Iterator[PCMChunk]:
    """Frame an f32le stream with a hard decoded-frame cap.

    Reads at most one chunk plus one frame beyond the cap. The extra frame is
    only used to distinguish exact EOF from truncated/over-limit output.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if type(channels) is not int or not 1 <= channels <= 64:
        raise ValueError("channels must be an integer from 1 to 64")
    if type(chunk_frames) is not int or chunk_frames <= 0:
        raise ValueError("chunk_frames must be a positive integer")
    if type(max_frames) is not int or max_frames <= 0:
        raise ValueError("max_frames must be a positive integer")
    if type(start_sample) is not int or start_sample < 0:
        raise ValueError("start_sample must be a nonnegative integer")

    frame_bytes = 4 * channels
    next_sample = start_sample
    remaining = max_frames
    while remaining:
        count = min(chunk_frames, remaining)
        wanted = count * frame_bytes
        parts = []
        size = 0
        while size < wanted:
            part = stream.read(wanted - size)
            if not part:
                break
            parts.append(part)
            size += len(part)
        if not size:
            return
        raw = parts[0] if len(parts) == 1 else b"".join(parts)
        if len(raw) % frame_bytes:
            raise ValueError("decoder returned an incomplete PCM frame")
        frames = len(raw) // frame_bytes
        if frames > count:
            raise ValueError("decoder exceeded requested bounded read")
        samples = np.frombuffer(raw, dtype="<f4").reshape(frames, channels)
        yield PCMChunk(samples, sample_rate, next_sample, stream_id=stream_id)
        next_sample += frames
        remaining -= frames
        if frames < count:
            return

    extra = stream.read(frame_bytes)
    if extra:
        if len(extra) != frame_bytes:
            raise ValueError("decoder ended with an incomplete PCM frame")
        raise ValueError("decoded audio exceeds configured frame limit")
