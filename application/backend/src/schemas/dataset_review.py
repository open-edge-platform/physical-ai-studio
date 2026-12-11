from typing import Annotated

from pydantic import BaseModel, Field


class KeptFrameRange(BaseModel):
    """One contiguous episode-local interval; end is exclusive."""

    start: Annotated[int, Field(ge=0, strict=True)]
    end: Annotated[int, Field(gt=0, strict=True)]


class EpisodeReviewUpdate(BaseModel):
    kept_range: KeptFrameRange | None


class ReviewReason(BaseModel):
    message: str
    frame: int


class EpisodeReview(EpisodeReviewUpdate):
    episode_index: int
    reasons: list[ReviewReason]
    suggested_range: KeptFrameRange | None
    reviewed: bool
