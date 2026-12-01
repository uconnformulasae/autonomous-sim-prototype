"""
@file runlog.py
@brief Save everything a script prints (output and errors) to a text file in its run folder.

Every script that makes an output folder calls capture() first thing, so its
output is recorded from the very first line, and attach() once the folder
exists. From then on the terminal and the file get the same text, so nothing
important lives only in the terminal:

    console.txt in the run folder
        a header (date, command, working folder, Python), then everything printed:
        the settings, per-generation lines, test and lap-comparison tables, the
        final summary, warnings, and the traceback if the script crashes.

Lines are flushed to disk as they are printed, so the file is complete up to
the moment a run is stopped with Ctrl+C or crashes. Resuming a run appends to
its console.txt under a new header.

    from runlog import capture, attach
    capture()                  # start of main(): keeps lines printed before the folder exists
    ...
    attach(run_dir)            # once the folder exists: writes those lines, then follows live
"""

import os
import platform
import sys
import time

LOG_NAME = 'console.txt'


class _Tee:
    """@brief Stream that writes to the original stream and to the log (or a buffer until there is one)."""

    def __init__(self, stream, log):
        self._stream = stream
        self._log = log

    def write(self, text):
        n = self._stream.write(text)
        self._log.write(text)
        return n

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def __getattr__(self, name):  # isatty, encoding, fileno, ... come from the real stream
        return getattr(self._stream, name)


class _Log:
    """@brief Holds text in memory until a file is attached, then appends to the file and flushes."""

    def __init__(self):
        self.buffer = []
        self.file = None

    def write(self, text):
        if self.file is None:
            self.buffer.append(text)
        else:
            self.file.write(text)
            self.file.flush()

    def flush(self):
        if self.file is not None:
            self.file.flush()


_log = None


def capture():
    """@brief Start recording stdout and stderr (kept in memory until attach()). Safe to call twice."""
    global _log
    if _log is not None:
        return
    _log = _Log()
    sys.stdout = _Tee(sys.stdout, _log)
    sys.stderr = _Tee(sys.stderr, _log)


def attach(folder, name=LOG_NAME):
    """@brief Write everything recorded so far to folder/name and keep appending as output continues.

    @param folder The run folder (must exist).
    @param name   File name inside it.
    @return str Path of the log file.
    """
    capture()
    path = os.path.join(folder, name)
    if _log.file is not None:
        if os.path.abspath(_log.file.name) == os.path.abspath(path):
            return path
        _log.file.close()
    new = not os.path.exists(path)
    f = open(path, 'a', encoding='utf-8', errors='replace')
    f.write(('' if new else '\n\n') + '=' * 78 + '\n'
            f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {" ".join([os.path.basename(sys.argv[0])] + sys.argv[1:])}\n'
            f'folder {os.getcwd()}  |  Python {platform.python_version()} on {platform.system()}\n'
            + '=' * 78 + '\n')
    f.write(''.join(_log.buffer))
    f.flush()
    _log.buffer = []
    _log.file = f
    return path
