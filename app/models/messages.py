"""Typed messages shared by capture and translation processes."""

from typing import Any, Literal, TypedDict


class VadRegion(TypedDict):
    start_sample: int
    end_sample: int
    speech_samples: int
    member_count: int


class BatchRegion(TypedDict):
    start_sample: int
    end_sample: int
    speech_samples: int
    member_count: int
    packed_samples: int
    boundary_gap_seconds: float
    parts: list[VadRegion]


class AudioItem(TypedDict):
    n: int
    pcm: bytes
    retry_pcm: bytes
    source_start: float
    source_end: float
    duration: float
    speech_duration: float
    member_count: int
    boundary_gap_seconds: float
    split_pcm: tuple[bytes, bytes] | None
    created_at: float
    source_ready_at: float


class SummaryEntry(TypedDict):
    duration: float
    latency: float
    queue_wait: float
    caption_lag: float
    words: int
    retried: bool


ControlKind = Literal["ready", "caption", "warning", "status", "cancelled", "error"]
ControlMessage = tuple[ControlKind, Any]
