"""
Lightweight stdout tee logger for saving reduction reports (e.g., report.txt).
Works in both Jupyter Notebooks and standalone Python scripts.
"""

import re
import sys
import atexit
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class _TeeStream:
    """Forwards writes to both the original stdout and a log file."""

    def __init__(self, original_stream, log_file):
        self._original = original_stream
        self._log_file = log_file

    def write(self, text):
        self._original.write(text)
        self._log_file.write(text)
        self._log_file.flush() 
        return len(text)

    def flush(self):
        self._original.flush()
        self._log_file.flush()

    def __getattr__(self, name):
        # Preserve Jupyter OutStream / TTY attributes
        return getattr(self._original, name)


@contextmanager
def log_report(report_path="report.txt", mode="a", title=None):
    """
    Context manager that tees stdout to `report_path` while still displaying
    everything on screen.

    Parameters
    ----------
    report_path : str or Path
        Destination log file (e.g., "report.txt" or sci_dir / "report.txt").
    mode : {"w", "a"}
        "w" to start a fresh file, "a" to append to an existing report.
    title : str, optional
        Optional section header written with a UTC timestamp at the start.
    """
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    original_stdout = sys.stdout
    with open(report_path, mode, encoding="utf-8") as log_file:
        if title:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            log_file.write(f"\n{'=' * 70}\n{title}  [{ts}]\n{'=' * 70}\n")
            log_file.flush()

        sys.stdout = _TeeStream(original_stdout, log_file)
        try:
            yield report_path
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout


# --- Optional session helpers for multi-cell Jupyter Notebooks ---
_ACTIVE_SESSION = {"stdout": None, "file": None}


def start_report(report_path="report.txt", overwrite=True, title="HFOSC Reduction Report"):
    """Start mirroring stdout to `report_path` across multiple notebook cells."""
    stop_report()  # Close any previous session safely
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    mode = "w" if overwrite else "a"
    log_file = open(report_path, mode, encoding="utf-8")
    if title:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        log_file.write(f"{'=' * 70}\n{title}  [{ts}]\n{'=' * 70}\n")
        log_file.flush()

    _ACTIVE_SESSION["stdout"] = sys.stdout
    _ACTIVE_SESSION["file"] = log_file
    sys.stdout = _TeeStream(_ACTIVE_SESSION["stdout"], log_file)
    print(f"[Logger] Recording reduction report to: {report_path.resolve()}")


def stop_report():
    """Stop mirroring stdout and close the active report file."""
    if _ACTIVE_SESSION["stdout"] is not None:
        sys.stdout = _ACTIVE_SESSION["stdout"]
        _ACTIVE_SESSION["stdout"] = None
    if _ACTIVE_SESSION["file"] is not None:
        _ACTIVE_SESSION["file"].flush()
        _ACTIVE_SESSION["file"].close()
        _ACTIVE_SESSION["file"] = None

atexit.register(stop_report)


# =============================================================================
# Diagnostic plot helpers (shared across reduction and calibration modules)
# =============================================================================

def extract_grism_number(header):
    """Extract an integer grism number from a FITS header's GRISM keyword, or None."""
    if header is None or not hasattr(header, "get"):
        return None
    raw = str(header.get("GRISM", "")).strip()
    if not raw:
        return None
    match = re.search(r"(?:grism|gr)\s*(\d+)", raw, re.IGNORECASE)
    if not match:
        match = re.search(r"(\d+)\s*$", raw)
    return int(match.group(1)) if match else None


def _sanitize_tag(value):
    """Sanitize a string into a safe filename tag."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("._-")


def resolve_plot_prefix(grism=None, header=None, plot_prefix=None, extra_headers=None):
    """
    Resolve a non-overwriting filename prefix (e.g. 'gr7', 'gr8', or custom tag)
    from an explicit ``plot_prefix``, ``grism`` argument, or FITS header keywords.
    """
    if plot_prefix is not None and str(plot_prefix).strip():
        tag = _sanitize_tag(plot_prefix)
        if tag:
            return tag

    if grism is not None:
        raw = str(grism).strip()
        match = re.search(r"(?:grism|gr)?\s*(\d+)", raw, re.IGNORECASE)
        if match and raw.replace(" ", "").lower().lstrip("grism").isdigit():
            return f"gr{int(match.group(1))}"
        tag = _sanitize_tag(raw)
        if tag:
            return tag

    headers = [h for h in ([header] + list(extra_headers or [])) if h is not None]
    for hdr in headers:
        g = extract_grism_number(hdr)
        if g is not None:
            return f"gr{g}"

    for hdr in headers:
        if hasattr(hdr, "get"):
            obj = str(hdr.get("OBJECT", "")).strip()
            if obj and obj.upper() != "ACTIVE":
                tag = _sanitize_tag(obj)
                if tag:
                    return tag

    return None


def save_diagnostic_plot(fig, plot_name, plot_dir="plots", prefix=None, dpi=150):
    """
    Save a diagnostic Matplotlib figure as a PNG if ``plot_dir`` is enabled.

    Returns the saved ``Path``, or ``None`` if ``plot_dir`` is ``None``/``False``.
    """
    if plot_dir is None or plot_dir is False:
        return None

    out_dir = Path(plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{plot_name}" if prefix else plot_name
    out_path = out_dir / f"{stem}.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    print(f"[Plot] Saved diagnostic plot to: {out_path}")
    return out_path
