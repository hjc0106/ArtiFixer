from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_artifixer_front_views_pipeline.sh"
REGENERATE_PATH = REPO_ROOT / "worldact" / "scripts" / "regenerate_object_trajectory.py"


def test_front_view_zoom_options_preserve_legacy_defaults() -> None:
    script = SCRIPT_PATH.read_text()
    assert "FRONT_VIEWS_EDGE_MARGIN=${FRONT_VIEWS_EDGE_MARGIN:-0.12}" in script
    assert "ALLOW_ALPHA_EDGE_CONTACT=${ALLOW_ALPHA_EDGE_CONTACT:-0}" in script
    assert "--edge-margin ${FRONT_VIEWS_EDGE_MARGIN}" in script
    assert "${trajectory_qc_arg}" in script


def test_scene_edge_contact_requires_explicit_opt_in() -> None:
    source = REGENERATE_PATH.read_text()
    assert '"--allow-alpha-edge-contact"' in source
    assert '"alpha_not_touching_edges": edge_hits == 0 or allow_alpha_edge_contact' in source
    assert '"alpha_edge_contact_allowed": allow_alpha_edge_contact' in source
