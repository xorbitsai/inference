"""A resident model process that speaks JSON lines on its standard streams."""

import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Lock, Thread
from time import perf_counter

from .host.encoding import child_environment
from .host.logging_setup import get_logger

log = get_logger("worker")


# For every command started on Windows: a service without a console would otherwise get
# a console window per command, brought to the front each time. Zero elsewhere.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Worker:
    """Read exactly one JSON message per line from a persistent model process.

    Unless ``quiet`` is set, the process's diagnostics are copied to this process's stderr as
    well as to its log file, so a failure is visible where the song was started.
    """

    def __init__(self, command: list[str], logfile: Path, *, on_load=None, quiet: bool = False, name: str = "model"):
        self.on_load = on_load
        self.quiet = quiet
        self.name = name
        log.debug("spawning the {} worker: {}", name, subprocess.list2cmdline(command))
        self.log = logfile.open("ab")
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log if quiet else subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=NO_WINDOW,
                # A plan can hold any script: the child speaks UTF-8 whatever the code page.
                env=child_environment(),
            )
        except Exception:
            self.log.close()
            raise
        self.ready = None
        self.tee = None
        if not quiet:
            self.tee = Thread(target=self.copy_stderr, daemon=True)
            self.tee.start()
        # Control messages (pause, resume, cancel) are sent from other threads than the job's.
        self.writing = Lock()

    def record(self, text: str):
        """Write one diagnostic line to the log and, unless quiet, to the terminal."""
        self.log.write(text.encode("utf-8"))
        self.log.flush()
        if not self.quiet:
            try:
                sys.stderr.write(text)
                sys.stderr.flush()
            except UnicodeEncodeError:
                # A terminal whose code page is not UTF-8 still shows the line, escaped.
                encoding = getattr(sys.stderr, "encoding", None) or "ascii"
                try:
                    sys.stderr.write(text.encode(encoding, "backslashreplace").decode(encoding))
                    sys.stderr.flush()
                except (ValueError, OSError):
                    pass
            except (ValueError, OSError):
                # A closed or capturing stderr must not stop the model process.
                pass

    def copy_stderr(self):
        """Copy the model process's own diagnostics until it closes its end of the pipe."""
        try:
            for line in self.process.stderr:
                self.record(line)
        except (ValueError, OSError):
            # The pipe was closed by close() while a line was being read.
            pass

    def read(self):
        """Ignore third-party startup messages while retaining their evidence."""
        while line := self.process.stdout.readline():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                self.record(line)
                continue
            if isinstance(obj, dict) and obj.get("event") in ("model_load", "model_warmup"):
                if obj.get("event") == "model_load":
                    self.report_load(obj)
                elif obj.get("status") == "warmed":
                    log.debug("{} warm-up: {} {:.2f} s", self.name, obj.get("component"), obj.get("seconds", 0.0))
                if self.on_load is not None:
                    self.on_load(obj)
                continue
            if isinstance(obj, dict) and ("event" in obj or "result" in obj or "error" in obj or "ready" in obj):
                return obj
        # The process closed its protocol stream; let its last diagnostics reach the terminal
        # before this process reports the exit.
        if self.tee is not None:
            self.tee.join(timeout=1)
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        code = self.process.poll()
        reason = " (ended by the system, usually when memory runs out)" if code == -9 else ""
        log.error(
            "the {} worker exited: {}{} (see {}); the next song starts it again", self.name, code, reason, self.log.name
        )
        raise RuntimeError(f"model worker exited: {code}{reason} (see {self.log.name}); the next song starts it again")

    def report_load(self, event):
        """Show each model's loading and measured load time while the worker starts."""
        if event.get("status") == "loading":
            log.info("{}: loading {} from {}", self.name, event.get("name"), event.get("path"))
        elif event.get("status") == "loaded":
            log.info("{}: {} loaded in {:.2f} s", self.name, event.get("name"), event.get("seconds", 0.0))
        elif event.get("status") == "failed":
            log.error("{}: {} failed to load: {}", self.name, event.get("name"), event.get("error"))

    def wait_ready(self):
        if self.ready is None:
            reply = self.read()
            while reply.get("event") != "ready" and "ready" not in reply:
                if "error" in reply or reply.get("event") == "error":
                    raise RuntimeError(f"worker startup failed: {reply}")
                reply = self.read()
            self.ready = reply
            details = {
                key: value
                for key, value in reply.items()
                if key in ("backend", "device", "weight_precision", "checkpoint", "max_batch")
            }
            log.success("{} worker ready{}", self.name, f": {details}" if details else "")

    def send(self, request: dict):
        self.wait_ready()
        log.debug("request to the {} worker: {}", self.name, " ".join(sorted(request)))
        line = json.dumps(request, ensure_ascii=False)
        with self.writing:
            print(line, file=self.process.stdin, flush=True)

    def call(self, request: dict):
        self.send(request)
        return self.receive()

    def receive(self):
        response = self.read()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    def stream(self):
        """Drain language model events while the DiT and decoder own the orchestration thread."""
        packets = Queue(maxsize=8192)

        def read_until_done():
            first_music = last_music = None
            music_count = 0
            try:
                while True:
                    reply = self.read()
                    if reply.get("stage") == "music":
                        if reply.get("event") == "delta" and reply.get("music_tokens"):
                            last_music = perf_counter()
                            first_music = last_music if first_music is None else first_music
                            music_count += len(reply["music_tokens"])
                        elif reply.get("event") == "stage_end" and first_music is not None:
                            # Record pipe arrival before the coordinator handles audio windows.
                            reply.update(music_count=music_count, first_music_at=first_music, last_music_at=last_music)
                    packets.put(reply)
                    if reply.get("event") in ("error", "result"):
                        return
            except Exception as error:
                packets.put(error)

        reader = Thread(target=read_until_done, daemon=True)
        reader.start()
        return packets, reader

    def detach(self):
        """Release the pipes and the log of a process that has finished or exited."""
        log.debug("detaching the {} worker", self.name)
        if self.tee is not None:
            self.tee.join(timeout=5)
        if self.process.stderr is not None:
            self.process.stderr.close()
        self.process.stdout.close()
        self.log.close()

    def close(self):
        log.debug("closing the {} worker", self.name)
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            # A model that exited on its own has already closed its end of the pipe.
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.detach()
