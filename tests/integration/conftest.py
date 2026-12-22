import os

import pytest

FAIL_ON_SKIP_ENV = "FUTBOL_EYE_FAIL_ON_SKIP"


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail the run when a test or module was skipped and the environment forbids it.

    Set in the `test` stage of the Docker image, where nothing has a reason to be skipped.
    """
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter is not None else []
    if os.environ.get(FAIL_ON_SKIP_ENV) and skipped:
        reporter.write_line("")
        reporter.write_line(f"{len(skipped)} skipped, forbidden by {FAIL_ON_SKIP_ENV}", red=True)
        for report in skipped:
            reporter.write_line(f"  {report.nodeid}: {report.longrepr}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
