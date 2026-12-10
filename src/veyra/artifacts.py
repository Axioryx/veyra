"""Bounded static metadata for caller-authorized local files."""

import hashlib
import math
import os
import stat
import struct
from collections import Counter
from pathlib import Path

import pefile

_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_NOCTTY", 0)
)
_EXPORT_DIRECTORY = pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]
_IMPORT_DIRECTORY = pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]


def _unsafe_path(path: Path) -> bool:
    if "\0" in path.name:
        return True
    if os.name != "nt":
        return False
    # UNC/device namespaces, alternate data streams, and DOS device names are not
    # ordinary local paths. os.path.isreserved was added in Python 3.13.
    if path.drive.startswith("\\\\") or ":" in path.name:
        return True
    is_reserved = getattr(os.path, "isreserved", None)
    return is_reserved(path) if is_reserved is not None else path.is_reserved()


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _read_local_file(path: Path, max_bytes: int) -> tuple[bytes | None, int | None, str | None]:
    path = path.absolute()
    if _unsafe_path(path):
        return None, None, "unsafe_path"

    for parent in reversed(path.parents):
        if _unsafe_path(parent):
            return None, None, "unsafe_path"
        info = parent.lstat()
        if _is_link(info):
            return None, None, "unsafe_path"
        if not stat.S_ISDIR(info.st_mode):
            return None, None, "not_regular_file"

    info = path.lstat()
    if _is_link(info):
        return None, None, "unsafe_path"
    if not stat.S_ISREG(info.st_mode):
        return None, None, "not_regular_file"
    if info.st_size > max_bytes:
        return None, info.st_size, "size_limit_exceeded"

    fd = os.open(path, _READ_FLAGS)
    try:
        before = os.fstat(fd)
        if _is_link(before) or not stat.S_ISREG(before.st_mode):
            return None, None, "not_regular_file"
        if not os.path.samestat(info, before):
            return None, None, "file_changed"
        size = before.st_size
        if size > max_bytes:
            return None, size, "size_limit_exceeded"
        data = os.read(fd, size)
        after = os.fstat(fd)
        if (
            len(data) != size
            or after.st_size != size
            or after.st_mtime_ns != before.st_mtime_ns
            or after.st_ctime_ns != before.st_ctime_ns
        ):
            return None, after.st_size, "file_changed"
    finally:
        os.close(fd)
    return data, size, None


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    size = len(data)
    return math.fsum((count / size) * math.log2(size / count) for count in Counter(data).values())


def _parse_pe(data: bytes) -> dict[str, object]:
    with pefile.PE(data=data, fast_load=True) as pe:
        header, optional = pe.FILE_HEADER, pe.OPTIONAL_HEADER
        sections = pe.sections
        directory_count = optional.NumberOfRvaAndSizes
        header_end = (
            optional.get_file_offset() + header.SizeOfOptionalHeader + 40 * header.NumberOfSections
        )
        if (
            pe.DOS_HEADER.e_lfanew < 64
            or pe.PE_TYPE not in (
                pefile.OPTIONAL_HEADER_MAGIC_PE,
                pefile.OPTIONAL_HEADER_MAGIC_PE_PLUS,
            )
            or not sections
            or len(sections) != header.NumberOfSections
            or directory_count > len(optional.DATA_DIRECTORY)
            or optional.sizeof() + 8 * directory_count > header.SizeOfOptionalHeader
            or not header_end <= optional.SizeOfHeaders <= len(data)
        ):
            raise pefile.PEFormatError("Invalid PE headers")
        if any(
            section.SizeOfRawData
            and (
                section.PointerToRawData < optional.SizeOfHeaders
                or section.PointerToRawData + section.SizeOfRawData > len(data)
            )
            for section in sections
        ):
            raise pefile.PEFormatError("Invalid PE section data")

        directories = optional.DATA_DIRECTORY
        import_library_count = import_symbol_count = export_symbol_count = 0
        for index, minimum_size in ((_EXPORT_DIRECTORY, 40), (_IMPORT_DIRECTORY, 20)):
            if index >= directory_count:
                continue
            entry = directories[index]
            rva, size = entry.VirtualAddress, entry.Size
            if not (rva or size):
                continue
            if not rva or size < minimum_size:
                raise pefile.PEFormatError("Invalid PE data directory")
            offset = pe.get_offset_from_rva(rva)
            if not 0 <= offset <= len(data) - size:
                raise pefile.PEFormatError("Truncated PE data directory")
            directory_header = pe.get_data(rva, minimum_size)
            if len(directory_header) < minimum_size:
                raise pefile.PEFormatError("Truncated PE data directory")
            if index == _EXPORT_DIRECTORY:
                exports = pe.parse_export_directory(rva, size)
                if exports is None:
                    raise pefile.PEFormatError("Invalid PE export directory")
                export_symbol_count = len(exports.symbols)
            else:
                # pefile sometimes parses imports while classifying driver sections.
                imports = getattr(pe, "DIRECTORY_ENTRY_IMPORT", None)
                if imports is None:
                    imports = pe.parse_import_directory(rva, size)
                if imports:
                    import_library_count = len(imports)
                    import_symbol_count = sum(len(entry.imports) for entry in imports)
                elif any(directory_header):
                    raise pefile.PEFormatError("Invalid PE import directory")

        # Use only fixed labels and numeric aggregates. Do not return paths,
        # offsets, names, or parser messages taken from the input.
        return {
            "machine": pefile.MACHINE_TYPE.get(header.Machine, "unknown"),
            "bitness": 32 if pe.PE_TYPE == pefile.OPTIONAL_HEADER_MAGIC_PE else 64,
            "subsystem": pefile.SUBSYSTEM_TYPE.get(optional.Subsystem, "unknown"),
            "is_dll": pe.is_dll(),
            "section_count": len(sections),
            "sections": [
                {
                    "raw_size_bytes": section.SizeOfRawData,
                    "virtual_size_bytes": section.Misc_VirtualSize,
                    "readable": section.IMAGE_SCN_MEM_READ,
                    "writable": section.IMAGE_SCN_MEM_WRITE,
                    "executable": section.IMAGE_SCN_MEM_EXECUTE,
                }
                for section in sections
            ],
            "import_library_count": import_library_count,
            "import_symbol_count": import_symbol_count,
            "export_symbol_count": export_symbol_count,
            "parser_warning_count": len(pe.get_warnings()),
        }


def analyze_file(path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> dict:
    """Fingerprint a local regular file without executing it or observing runtime behavior.

    Completed reads include hashes and Shannon entropy, including malformed MZ
    candidates. Rejected or failed reads have no partial fingerprints. PE
    metadata reflects only headers, sections, and ordinary imports/exports;
    even a clean parse is not a determination of whether the file can run.
    """
    if max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")

    result = {
        "status": "ok",
        "analysis_mode": "static_only",
        "runtime_observed": False,
        "kind": "unknown",
        "size_bytes": None,
        "hashes": None,
        "entropy_bits_per_byte": None,
        "pe": None,
        "error": None,
    }
    try:
        data, size, error = _read_local_file(path, max_bytes)
    except OSError:
        result.update(status="error", error="read_failed")
        return result
    result["size_bytes"] = size
    if data is None:
        result.update(status="error" if error == "file_changed" else "rejected", error=error)
        return result

    result["hashes"] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "sha1": hashlib.sha1(data, usedforsecurity=False).hexdigest(),
        "md5": hashlib.md5(data, usedforsecurity=False).hexdigest(),
    }
    result["entropy_bits_per_byte"] = _entropy(data)
    if not data.startswith(b"MZ"):
        result["kind"] = "non_pe"
        return result

    try:
        metadata = _parse_pe(data)
    except (pefile.PEFormatError, struct.error, UnicodeDecodeError):
        result.update(status="malformed", kind="pe_candidate", error="invalid_pe")
    else:
        result.update(
            status="warning" if metadata["parser_warning_count"] else "ok",
            kind="pe",
            pe=metadata,
        )
    return result
