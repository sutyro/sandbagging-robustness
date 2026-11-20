from sandbagging_replication.utils.paths import LOGS_DIR, PROJECT_ROOT, RESULTS_DIR


def test_project_root_is_repository_root():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_results_dirs_are_inside_project():
    assert RESULTS_DIR.parent == PROJECT_ROOT
    assert LOGS_DIR.parent == RESULTS_DIR
