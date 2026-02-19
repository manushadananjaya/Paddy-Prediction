"""
schemas.py — Pydantic request / response models for the Paddy Prediction API
"""

from __future__ import annotations
from typing import Optional, List
from pydantic import BaseModel, Field


class PaddyInput(BaseModel):
    """All features required for a single district-season prediction."""
    Year:            int   = Field(..., ge=2000, le=2050, example=2023)
    Season:          str   = Field(..., example="Yala", description="Yala or Maha")
    District:        str   = Field(..., example="AMPARA")

    Sown_Major:      Optional[float] = Field(None, ge=0, example=60510.0)
    Sown_Minor:      Optional[float] = Field(None, ge=0, example=2308.0)
    Sown_Rainfed:    Optional[float] = Field(None, ge=0, example=366.0)
    Sown_Total:      Optional[float] = Field(None, ge=0, example=63184.0)

    Harvest_Major:   Optional[float] = Field(None, ge=0, example=60506.0)
    Harvest_Minor:   Optional[float] = Field(None, ge=0, example=2304.0)
    Harvest_Rainfed: Optional[float] = Field(None, ge=0, example=366.0)
    Harvest_Total:   Optional[float] = Field(None, ge=0, example=63176.0)

    Yield_Major:     Optional[float] = Field(None, ge=0, example=4358.0)
    Yield_Minor:     Optional[float] = Field(None, ge=0, example=3986.0)
    Yield_Rainfed:   Optional[float] = Field(None, ge=0, example=3251.0)
    Yield_Avg:       Optional[float] = Field(None, ge=0, example=4338.0)

    Nett_Extent:     Optional[float] = Field(None, ge=0, example=60377.0)

    class Config:
        json_schema_extra = {
            "example": {
                "Year": 2023, "Season": "Yala", "District": "AMPARA",
                "Sown_Major": 60510, "Sown_Minor": 2308, "Sown_Rainfed": 366,
                "Sown_Total": 63184, "Harvest_Major": 60506, "Harvest_Minor": 2304,
                "Harvest_Rainfed": 366, "Harvest_Total": 63176,
                "Yield_Major": 4358, "Yield_Minor": 3986, "Yield_Rainfed": 3251,
                "Yield_Avg": 4338, "Nett_Extent": 60377,
            }
        }


class PredictionResponse(BaseModel):
    predicted_total_production_mt: float = Field(
        ..., description="Predicted paddy Total Production in metric tonnes (MT)"
    )
    model_used: str
    input_summary: dict


class FeatureContribution(BaseModel):
    feature:    str
    shap_value: float
    direction:  str   # "increases" or "decreases"


class ExplainResponse(BaseModel):
    predicted_total_production_mt: float
    base_value_mt:                 float
    top_features:                  List[FeatureContribution]
    model_used:                    str


class HealthResponse(BaseModel):
    status:      str
    model:       str
    api_version: str = "1.0.0"
