"""Database lookups shared by analysis, report, and retention workflows."""

from sqlalchemy.orm import Session

from backend.app.db.models import AnalysisResult, Report


def _results_for_analysis(db: Session, analysis_id: str):
    return db.query(AnalysisResult).filter(AnalysisResult.analysis_id == analysis_id)


def list_analysis_results(db: Session, analysis_id: str) -> list[AnalysisResult]:
    return _results_for_analysis(db, analysis_id).all()


def latest_analysis_result(db: Session, analysis_id: str) -> AnalysisResult | None:
    return _results_for_analysis(db, analysis_id).order_by(AnalysisResult.created_at.desc()).first()


def find_analysis_report(db: Session, analysis_id: str) -> Report | None:
    return db.query(Report).filter(Report.analysis_id == analysis_id).first()
