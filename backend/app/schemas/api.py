from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from app.schemas.inspection import InspectionResult, Status

Decision = Literal["confirm_pass", "confirm_fail", "unsure"]


class Evidence(BaseModel):
    original_url: str
    annotated_url: str


class InspectionResponse(BaseModel):
    inspection_id: str
    created_at: datetime
    result: InspectionResult
    evidence: Evidence
    timings_ms: dict[str, float]


class ProductInfo(BaseModel):
    product: str
    spec_version: str
    description: str
    weights_present: bool
    detector_loaded: bool


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded" (a product's weights file is missing)
    products: list[ProductInfo]


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class InspectionSummary(BaseModel):
    """One row of the history list. The full result is fetched separately."""
    inspection_id: str
    created_at: datetime
    product: str
    spec_version: str
    status: Status
    image_name: str
    detector: str
    finding_codes: list[str]
    total_ms: float
    latest_review: Decision | None = None  # newest reviewer opinion; None = not reviewed


class InspectionList(BaseModel):
    items: list[InspectionSummary]
    total: int  # rows matching the filters, ignoring limit/offset
    limit: int
    offset: int


class ReviewIn(BaseModel):
    decision: Decision
    reviewer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""


class ReviewOut(BaseModel):
    """A reviewer's opinion. It is NOT ground truth and never changes the inspection's own status."""
    review_id: str
    inspection_id: str
    created_at: datetime
    decision: Decision
    reviewer: str
    note: str