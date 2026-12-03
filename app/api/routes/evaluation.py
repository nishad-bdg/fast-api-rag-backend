from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_results_dir
from app.core.config import get_settings
from app.schemas.evaluation import EvaluationReport
from app.services.evaluation import read_results

router = APIRouter(tags=["evaluation"])


# read-only on purpose: a run costs money and the API has no authentication
@router.get("/evaluation")
def evaluation(directory: Annotated[Path, Depends(get_results_dir)]) -> EvaluationReport:
    try:
        results = read_results(directory)
    except FileNotFoundError as error:
        raise HTTPException(404, "No evaluation results yet. Run the evaluation first.") from error
    settings = get_settings()
    defaults = {name: getattr(settings, name)
                for name in ("embedding_model", "chunk_size", "chunk_overlap")}
    return EvaluationReport.model_validate({"defaults": defaults} | results)
