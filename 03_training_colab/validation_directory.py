"""Temporary validation fixtures, with a process-local fallback for read-only hosts."""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace


class MemPath:
    """A file or directory in one validation run's private tree."""

    def __init__(self, entries, key):
        self._entries = entries
        self._key = key

    def __truediv__(self, name):
        return MemPath(self._entries, self._key / name)

    @property
    def parent(self):
        return MemPath(self._entries, self._key.parent)

    @property
    def name(self):
        return self._key.name

    @property
    def suffix(self):
        return self._key.suffix

    def with_suffix(self, suffix):
        return MemPath(self._entries, self._key.with_suffix(suffix))

    def relative_to(self, other):
        if other._entries is not self._entries:
            raise ValueError("Paths belong to different directories")
        return self._key.relative_to(other._key)

    def exists(self):
        return self._key in self._entries

    def is_file(self):
        return self._entries.get(self._key) is not None

    def mkdir(self, parents=False, exist_ok=False):
        if self.exists():
            if not exist_ok or self.is_file():
                raise FileExistsError(self._key)
            return
        if parents:
            self.parent.mkdir(parents=True, exist_ok=True)
        self._check_parent()
        self._entries[self._key] = None

    def _check_parent(self):
        if not self.parent.exists():
            raise FileNotFoundError(self._key.parent)
        if self.parent.is_file():
            raise NotADirectoryError(self._key.parent)

    def glob(self, pattern):
        for key in self._entries:
            if key != self._key and key.parent == self._key and key.match(pattern):
                yield MemPath(self._entries, key)

    def read_bytes(self):
        if not self.exists():
            raise FileNotFoundError(self._key)
        if not self.is_file():
            raise IsADirectoryError(self._key)
        return self._entries[self._key]

    def write_bytes(self, data):
        self._check_parent()
        if self.exists() and not self.is_file():
            raise IsADirectoryError(self._key)
        self._entries[self._key] = bytes(data)
        return len(data)

    def stat(self):
        return SimpleNamespace(st_size=len(self.read_bytes()))

    def read_text(self, encoding="utf8"):
        return self.read_bytes().decode(encoding)

    def write_text(self, text, encoding="utf8", newline=None):
        if newline is not None:
            text = text.replace("\n", newline)
        self.write_bytes(text.encode(encoding))
        return len(text)

    def replace(self, target):
        if target._entries is not self._entries:
            raise ValueError("Paths belong to different directories")
        data = self.read_bytes()
        if self._key != target._key:
            target.write_bytes(data)
            del self._entries[self._key]
        return target


@contextmanager
def validation_directory():
    try:
        directory = tempfile.TemporaryDirectory()
    except (PermissionError, FileNotFoundError):
        # With no usable default temp directory, tempfile reports FileNotFoundError.
        root = PurePosixPath(".")
        yield MemPath({root: None}, root)
    else:
        with directory as name:
            yield Path(name)
