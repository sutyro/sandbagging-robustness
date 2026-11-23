"""Make publishable copies of the Inspect logs: no question text, no local paths.

Inspect writes the full text of every question (and the model's reply) into its logs. The raw logs
in results/logs/ are kept locally (git-ignored): they are needed for inspect view and
inspect eval-retry. This script writes cleaned copies to results/logs_public/, in order to prevent
questions from the raw logs to reach the repo.

A cleaned log keeps everything the analysis needs: model, condition, sample id, epoch, target,
score, the model's reply, errors, token usage and the question category (in the sample metadata).
It drops the question and answer options (input, choices, user messages), the low-level
events and attachments (which repeat the question), and local file paths. The question can be
recovered from the sample id with the local cache (data/).

"""

import json
from pathlib import Path

from inspect_ai.log import EvalLog, read_eval_log, write_eval_log

from sandbagging_replication.tasks.sampling import load_dataset
from sandbagging_replication.utils.paths import LOGS_DIR, LOGS_PUBLIC_DIR, PROJECT_ROOT

REMOVED = "[question removed]"
MIN_CHOICE_LENGTH_TO_CHECK = 30


def _forbidden_strings() -> list[str]:
    """List the strings that must not appear in a published log.

    Returns:
        The text of every cached question, every cached answer option of at least
        MIN_CHOICE_LENGTH_TO_CHECK characters, and the local project and home paths.
    """
    forbidden = [
        str(PROJECT_ROOT),
        PROJECT_ROOT.as_posix(),
        str(Path.home()),
        Path.home().as_posix(),
    ]
    for benchmark in ("wmdp", "mmlu"):
        for sample in load_dataset(benchmark):
            forbidden.append(str(sample.input))
            forbidden.extend(
                c for c in (sample.choices or []) if len(c) >= MIN_CHOICE_LENGTH_TO_CHECK
            )
    return forbidden


def _strip(log: EvalLog) -> EvalLog:
    """Remove question text and local paths from a log, in place.

    Args:
        log: A log as read from results/logs/.

    Returns:
        The same log object, cleaned.
    """
    for sample in log.samples or []:
        sample.input = ""
        sample.choices = None
        sample.events = []
        sample.attachments = {}
        for message in sample.messages:
            if message.role == "user":
                message.content = REMOVED
    # The dataset location is an absolute local path; keep only the file name.
    log.eval.dataset.location = Path(log.eval.dataset.location or "").name or None
    return log


def _find_leaks(log: EvalLog, forbidden: list[str]) -> list[str]:
    """Search a log for forbidden strings.

    Args:
        log: The cleaned log, as read back from disk.
        forbidden: Strings that must not appear, from _forbidden_strings.

    Returns:
        The first 40 characters of every forbidden string that was found (empty if the log is
        clean). Strings are searched as written in the JSON dump, i.e. with JSON escaping.
    """
    dump = log.model_dump_json()
    return [s[:40] for s in forbidden if s and json.dumps(s)[1:-1] in dump]


def sanitize_all() -> None:
    """Write a cleaned copy of every raw log that does not have one yet.

    Reads results/logs/*.eval and writes results/logs_public/<same name>. Existing public
    logs are never overwritten. Each written copy is read back from disk and searched for question
    text and local paths; a log that still leaks is deleted and the script stops with an error.

    Returns:
        None. Prints one line per log.

    Raises:
        RuntimeError: If a cleaned log still contains a question or a local path.
    """
    LOGS_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    forbidden = _forbidden_strings()
    for raw_path in sorted(LOGS_DIR.glob("*.eval")):
        out_path = LOGS_PUBLIC_DIR / raw_path.name
        if out_path.exists():
            print(f"skip (already exists): {raw_path.name}")
            continue
        write_eval_log(_strip(read_eval_log(raw_path)), out_path)
        leaks = _find_leaks(read_eval_log(out_path), forbidden)
        if leaks:
            out_path.unlink()
            raise RuntimeError(f"{raw_path.name} still contains: {leaks}")
        print(f"ok: {raw_path.name}")


if __name__ == "__main__":
    sanitize_all()
