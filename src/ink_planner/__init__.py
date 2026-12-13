"""Image-to-stroke Chinese ink painting planning algorithms & ablation suite."""
from .ablation import AblationResult, build_combo_strokes, evaluate_rendered_painting, run_ablation_suite
from .detail_vectorize import extract_detail_strokes
from .diff_brush import DiffStageConfig, optimize_diff_stage
from .etf_greedy import GreedyPassSpec, plan_etf_greedy_baseline, run_etf_greedy_passes
from .preprocess import TargetAnalysis, analyze_target_image, save_analysis_sheet
from .shanshui_planner import XuanAblationResult, run_traditional_shanshui_pipeline, run_xuan_ablation_suite

__all__ = [
    "TargetAnalysis",
    "analyze_target_image",
    "save_analysis_sheet",
    "extract_detail_strokes",
    "GreedyPassSpec",
    "run_etf_greedy_passes",
    "plan_etf_greedy_baseline",
    "DiffStageConfig",
    "optimize_diff_stage",
    "AblationResult",
    "build_combo_strokes",
    "evaluate_rendered_painting",
    "run_ablation_suite",
    "XuanAblationResult",
    "run_traditional_shanshui_pipeline",
    "run_xuan_ablation_suite",
]
