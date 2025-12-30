from __future__ import annotations

import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass
class BotResult:
    timed_out: bool = False
    exited: bool = False
    line: str = ""


class BotProcess:
    def __init__(self, command: Sequence[str], *, cwd: Optional[Path] = None) -> None:
        self.command = list(command)
        self.cwd = cwd
        self.proc = subprocess.Popen(
            self.command,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._out_queue: "queue.Queue[str]" = queue.Queue()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stdout_thread.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                return
            self._out_queue.put(line.rstrip("\n"))

    def send_lines(self, lines: List[str]) -> None:
        if self.proc.poll() is not None:
            return
        assert self.proc.stdin is not None
        for line in lines:
            self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_line(self, timeout_s: float) -> BotResult:
        if self.proc.poll() is not None:
            return BotResult(exited=True)
        try:
            line = self._out_queue.get(timeout=timeout_s)
            return BotResult(line=line)
        except queue.Empty:
            return BotResult(timed_out=True)

    def terminate(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()

    def wait(self, timeout_s: float = 1.0) -> None:
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            pass
