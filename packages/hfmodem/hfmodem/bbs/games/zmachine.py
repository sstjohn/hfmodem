# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Zork I in an unmodified dumb Frotz, driven through its pipes.

The game asks for a line with ">" and the interpreter names its file prompts.
Checkpoints are immutable payload+metadata generations selected by one manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import uuid

from .base import GameEvent
from .door import InputProfile, ProcessAdapter

PROFILE = "dfrotz-hfmodem-v1"
SCRATCH = "game.qzl"
_FILENAME = re.compile(r"Please enter a filename \[(.*)\]: \Z")
_OVERWRITE = "Overwrite existing file? "
_COMMAND = re.compile(r"(?:^|: ?)>\Z")


def _sync_dir(path: Path) -> None:
    if os.name == 'nt':
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _quetzal(data: bytes) -> None:
    if len(data) < 12 or len(data) > 16777216 or data[:4] != b"FORM" or data[8:12] != b"IFZS":
        raise ValueError("invalid Quetzal checkpoint")
    if int.from_bytes(data[4:8], "big") + 8 != len(data):
        raise ValueError("incomplete Quetzal checkpoint")
    offset, chunks = 12, set()
    while offset + 8 <= len(data):
        chunks.add(data[offset:offset+4])
        size = int.from_bytes(data[offset+4:offset+8], "big")
        offset += 8 + size + (size % 2)
    if offset != len(data) or not {b"IFhd", b"Stks"} <= chunks or not ({b"CMem", b"UMem"} & chunks):
        raise ValueError("missing Quetzal state")


class Checkpoints:
    def __init__(self, directory: Path, identity: dict[str, str]):
        self.root = directory / "checkpoints"
        self.identity = identity

    def publish(self, source: Path) -> str:
        if source.is_symlink() or not source.is_file():
            raise ValueError("checkpoint is not a regular file")
        payload = source.read_bytes()
        _quetzal(payload)
        if self.root.is_symlink():
            raise ValueError("unsafe checkpoint root")
        self.root.mkdir(exist_ok=True)
        generation = uuid.uuid4().hex
        folder = self.root / generation
        folder.mkdir(mode=0o700)
        _write(folder / "payload.qzl", payload)
        metadata = {**self.identity, "sha256": hashlib.sha256(payload).hexdigest()}
        _write(folder / "metadata.json", json.dumps(metadata, sort_keys=True).encode())
        _sync_dir(folder)
        _sync_dir(self.root)
        previous = None
        try:
            previous = self._manifest()["current"]
        except FileNotFoundError:
            pass
        manifest = {"current": generation, "previous": previous}
        temporary = self.root / (".manifest-" + generation)
        _write(temporary, json.dumps(manifest, sort_keys=True).encode())
        os.replace(temporary, self.root / "manifest.json")
        _sync_dir(self.root)
        return generation

    def _manifest(self) -> dict:
        if self.root.is_symlink():
            raise ValueError("unsafe checkpoint root")
        path = self.root / "manifest.json"
        if path.is_symlink():
            raise ValueError("unsafe checkpoint manifest")
        return json.loads(path.read_text())

    def selected(self) -> tuple[str, Path]:
        generation = self._manifest()["current"]
        if not isinstance(generation, str) or len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation):
            raise ValueError("unsafe checkpoint generation")
        folder = self.root / generation
        if folder.is_symlink() or (folder / "payload.qzl").is_symlink() or (folder / "metadata.json").is_symlink():
            raise ValueError("unsafe checkpoint files")
        metadata = json.loads((folder / "metadata.json").read_text())
        if any(metadata.get(key) != value for key, value in self.identity.items()):
            raise ValueError("checkpoint belongs to another story")
        payload = (folder / "payload.qzl").read_bytes()
        _quetzal(payload)
        if metadata.get("sha256") != hashlib.sha256(payload).hexdigest():
            raise ValueError("checkpoint hash mismatch")
        return generation, folder / "payload.qzl"


class ZMachineAdapter(ProcessAdapter):
    capabilities = frozenset({"checkpoint", "restore", "structured_prompts"})

    def __init__(self, executable: Path, story: Path, *, runtime_sha256: str,
                 story_sha256: str, width: int = 80):
        self.story = Path(story).resolve()
        self.executable = Path(executable).resolve()
        self.runtime_sha256 = runtime_sha256
        self.identity = {"story_sha256": story_sha256}
        # A longer -R folder overruns this Frotz's file name buffer.
        super().__init__((str(self.executable), "-m", "-p", "-w", str(width), "-h", "100", "-R", ".", str(self.story)),
            profile=InputProfile(structured=True, max_input_bytes=78))
        self._line = ""
        self._recover = threading.Event()
        self._restored = False
        self._operation: str | None = None
        self._save_id: str | None = None
        self._managed = False

    def _prepare(self) -> None:
        for path, expected in ((self.story, self.identity["story_sha256"]),
                               (self.executable, self.runtime_sha256)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("installed game input identity changed")
        assert self.directory is not None
        self.checkpoints = Checkpoints(self.directory, self.identity)

    def submit(self, text: str, mode: str = "default") -> bool:
        # Frotz backslash commands include debug/hotkeys and embedded macros.
        if "\\" in text or mode not in {"line", "default", "pause"}:
            return False
        if text.lstrip().startswith("#"):
            return self._explain("Enter a game command without #.")
        # The save contains the rest of the input line. Restoring it would
        # run the restore again before the player gets another turn.
        if {"save", "restore"} <= set(re.findall(r"[a-z]+", text.lower())):
            return self._explain("Enter SAVE and RESTORE on separate lines.")
        return super().submit(text, mode)

    def _explain(self, message: str) -> bool:
        with self._mutex:
            if not self._ready or self._stop.is_set():
                return False
            self._ready = False
        self._emit(GameEvent("text", message + "\n>"))
        self._prompt("line")
        return True

    def recover_prompt(self) -> None:
        self._recover.set()

    def _idle(self) -> None:
        if self._recover.is_set():
            self._recover.clear()
            if not self._ready:
                self._operation = None
                self._emit(GameEvent("text", self._line + "\nGame still open. Enter an answer or a command.\n"))
                self._line = ""
                self._ready_for_line()

    def _ready_for_line(self) -> None:
        self._managed = self._restored = False
        self._prompt("line")

    def checkpoint(self) -> bool:
        return self._manage("save")

    def restore(self) -> bool:
        return self._manage("restore")

    def _manage(self, command: str) -> bool:
        self._managed = True
        self._managed = self.submit(command)
        return self._managed

    def _output(self, text: str, *, final: bool = False) -> None:
        *complete, self._line = (self._line + text).split("\n")
        if len(self._line.encode()) > self.profile.max_output_bytes:
            self._overflow = True
            self._stop.set()
            self._line = ""
            return
        for line in complete:
            if self._operation and line in {"Ok.", "Failed."}:
                self._finish(line == "Ok.")
            self._emit(GameEvent("text", line + "\n"))
        # With fewer than ten columns left dfrotz ends the prompt line.
        if not final and not self._line and complete and _COMMAND.search(complete[-1]):
            self._ready_for_line()
        elif final or _COMMAND.search(self._line):
            line, self._line = self._line, ""
            if line:
                self._emit(GameEvent("text", line))
            if not final:
                self._ready_for_line()
        elif prompt := _FILENAME.search(self._line):
            if before := self._line[:prompt.start()]:
                self._emit(GameEvent("text", before + "\n"))
            self._line = ""
            self._answer(self._offer(prompt[1]))
        elif self._line == _OVERWRITE:
            self._line, self._operation = "", "save"
            self._answer("y")

    def _answer(self, text: str) -> None:
        self._commands.put_nowait(text.encode() + b"\n")

    def _offer(self, default: str) -> str:
        """Name the scratch file, holding the selected save or nothing.

        Save and restore ask the same question. Only a save then asks whether to
        overwrite, and an empty file cannot be restored. A transcript is refused
        with a name that cannot be opened.
        """
        if not default.endswith(".qzl"):
            return "."
        assert self.directory is not None
        self._operation, self._save_id = "restore", None
        scratch = self.directory / SCRATCH
        scratch.unlink(missing_ok=True)
        # An existing checkpoint can itself resume at another RESTORE.
        if self._restored:
            self._managed = False
            scratch.write_bytes(b"")
            return SCRATCH
        try:
            self._save_id, source = self.checkpoints.selected()
            shutil.copyfile(source, scratch)
        except (ValueError, OSError):
            self._save_id = None
            scratch.write_bytes(b"")
        return SCRATCH

    def _finish(self, succeeded: bool) -> None:
        operation, self._operation = self._operation, None
        if operation == "save":
            try:
                if not succeeded:
                    raise ValueError("the game could not write its save")
                generation = self.checkpoints.publish(self.directory / SCRATCH)
                self._emit(GameEvent("saved", "Checkpoint saved.", checkpoint_id=generation))
            except (OSError, ValueError):
                self._refuse("Checkpoint publication failed; previous save retained.")
        elif succeeded:
            self._restored = True
            self._emit(GameEvent("restored", "Checkpoint restored.", checkpoint_id=self._save_id))
        elif self._restored:
            self._refuse("Enter RESTORE on a separate line.")
        else:
            self._refuse("The saved game could not be restored." if self._save_id
                         else "No compatible saved checkpoint is available.")

    def _refuse(self, reason: str) -> None:
        # The board ends a game on an error it did not ask for; a player's own
        # save or restore only needs telling.
        self._emit(GameEvent("error", reason) if self._managed else GameEvent("text", reason + "\n"))
