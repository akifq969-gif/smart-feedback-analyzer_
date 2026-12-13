"""Smart Feedback Analyzer - sentiment + topic analysis of customer reviews (az / en / ru)."""
from .hybrid import FeedbackAnalyzer, public_json
from .rule_engine import RuleConfig, analyze_rule
from .stats import compute_stats, parse_text_list, read_reviews_csv

__all__ = ["FeedbackAnalyzer", "public_json", "RuleConfig", "analyze_rule", "compute_stats",
           "read_reviews_csv", "parse_text_list"]
__version__ = "1.0.0"
