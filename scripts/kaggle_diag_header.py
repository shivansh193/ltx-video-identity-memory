# Diagnostics, injected by scripts/kaggle_run.py as the first lines of the first cell.
# Kaggle's CLI returns an empty log for a failed run, so everything is also written to /kaggle/working/run_log.txt,
# which is downloaded with the outputs even when the run errors.
import sys as _sys
import traceback as _tb

try:
    _LOG = open("/kaggle/working/run_log.txt", "a", buffering=1, encoding="utf-8")

    class _Tee:
        def __init__(self, stream):
            self._s = stream

        def write(self, x):
            try:
                _LOG.write(x)
            except Exception:
                pass
            return self._s.write(x)

        def flush(self):
            try:
                _LOG.flush()
            except Exception:
                pass
            return self._s.flush()

        def __getattr__(self, name):
            return getattr(self._s, name)

    _sys.stdout, _sys.stderr = _Tee(_sys.stdout), _Tee(_sys.stderr)

    def _log_exc(shell, etype, evalue, tb, tb_offset=None):
        _LOG.write("".join(_tb.format_exception(etype, evalue, tb)))
        _LOG.flush()
        shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)

    get_ipython().set_custom_exc((BaseException,), _log_exc)  # noqa: F821
    print("diagnostics on: stdout and tracebacks are copied to /kaggle/working/run_log.txt")
except Exception as _e:  # never let diagnostics break the run
    print("diagnostics not available:", _e)
