import errno
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from veyra.artifacts import analyze_file

_PE_HEADER = 0x80
_OPTIONAL_HEADER = _PE_HEADER + 24
_SECTION_HEADER = _OPTIONAL_HEADER + 0xE0


@pytest.fixture
def artifact_dir(tmp_path: Path) -> Path:
    return tmp_path.resolve()


@pytest.fixture
def pe_image() -> bytearray:
    # An inert PE32 layout with one data section, one import, and one export.
    image = bytearray(0x400)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, _PE_HEADER)
    struct.pack_into("<4sHHIIIHH", image, _PE_HEADER, b"PE\0\0", 0x14C, 1, 0, 0, 0, 0xE0, 0x2102)
    struct.pack_into("<H", image, _OPTIONAL_HEADER, 0x10B)
    struct.pack_into("<III", image, _OPTIONAL_HEADER + 16, 0x10F0, 0x1000, 0x1000)
    struct.pack_into("<III", image, _OPTIONAL_HEADER + 28, 0x400000, 0x1000, 0x200)
    struct.pack_into("<II", image, _OPTIONAL_HEADER + 56, 0x2000, 0x200)
    struct.pack_into("<H", image, _OPTIONAL_HEADER + 68, 3)
    struct.pack_into("<I", image, _OPTIONAL_HEADER + 92, 16)
    struct.pack_into("<IIII", image, _OPTIONAL_HEADER + 96, 0x1000, 0x80, 0x1080, 40)

    struct.pack_into(
        "<8sIIIIIIHHI", image, _SECTION_HEADER, b"private!", 0x200, 0x1000, 0x200, 0x200,
        0, 0, 0, 0, 0x40000040,
    )

    # Export directory, then the function entry, name pointer, and name ordinal.
    struct.pack_into(
        "<IIHHIIIIIII", image, 0x200, 0, 0, 0, 0, 0x1040, 1, 1, 1, 0x1028, 0x102C, 0x1030,
    )
    struct.pack_into("<IIH", image, 0x228, 0x10F0, 0x1058, 0)
    export_module = b"PrivateExports.dll\0"
    image[0x240 : 0x240 + len(export_module)] = export_module
    export_symbol = b"PrivateSymbol\0"
    image[0x258 : 0x258 + len(export_symbol)] = export_symbol

    # Import descriptor and lookup/address tables, each followed by a zero terminator.
    struct.pack_into("<IIIII", image, 0x280, 0x10A8, 0, 0, 0x10C0, 0x10B0)
    struct.pack_into("<I", image, 0x2A8, 0x10D0)
    struct.pack_into("<I", image, 0x2B0, 0x10D0)
    import_module = b"PrivateLib.dll\0"
    image[0x2C0 : 0x2C0 + len(import_module)] = import_module
    import_symbol = b"PrivateImport\0"
    image[0x2D2 : 0x2D2 + len(import_symbol)] = import_symbol
    return image


def test_fingerprints_non_pe_contents(artifact_dir: Path) -> None:
    data = b"\x00\x01\x02\x03" * 16
    artifact = artifact_dir / "private-sample.exe"
    artifact.write_bytes(data)

    report = analyze_file(artifact)

    assert report["status"] == "ok"
    assert report["kind"] == "non_pe"
    assert report["analysis_mode"] == "static_only"
    assert report["runtime_observed"] is False
    assert report["size_bytes"] == len(data)
    assert report["hashes"] == {
        "sha256": hashlib.sha256(data).hexdigest(),
        "sha1": hashlib.sha1(data, usedforsecurity=False).hexdigest(),
        "md5": hashlib.md5(data, usedforsecurity=False).hexdigest(),
    }
    assert report["entropy_bits_per_byte"] == pytest.approx(2.0)
    assert report["pe"] is None
    assert artifact.name not in json.dumps(report)


def test_reports_pe_aggregates_without_names(artifact_dir: Path, pe_image: bytearray) -> None:
    artifact = artifact_dir / "private-module.bin"
    artifact.write_bytes(pe_image)

    report = analyze_file(artifact)

    assert report["status"] == "ok"
    assert report["kind"] == "pe"
    assert report["runtime_observed"] is False
    pe = report["pe"]
    assert pe["machine"] == "IMAGE_FILE_MACHINE_I386"
    assert pe["bitness"] == 32
    assert pe["subsystem"] == "IMAGE_SUBSYSTEM_WINDOWS_CUI"
    assert pe["is_dll"] is True
    assert pe["sections"] == [
        {
            "raw_size_bytes": 0x200,
            "virtual_size_bytes": 0x200,
            "readable": True,
            "writable": False,
            "executable": False,
        }
    ]
    assert pe["import_library_count"] == 1
    assert pe["import_symbol_count"] == 1
    assert pe["export_symbol_count"] == 1
    encoded = json.dumps(report).lower()
    assert "private" not in encoded


@pytest.mark.parametrize("corruption", ["dos_header", "section_data", "data_directory"])
def test_malformed_pe_keeps_only_generic_fingerprints(
    artifact_dir: Path, pe_image: bytearray, corruption: str
) -> None:
    if corruption == "dos_header":
        data = b"MZprivate-payload"
    elif corruption == "section_data":
        data = bytes(pe_image[:0x210])
    else:
        struct.pack_into("<I", pe_image, _OPTIONAL_HEADER + 96, 0x5000)
        data = bytes(pe_image)
    artifact = artifact_dir / "private-malformed.bin"
    artifact.write_bytes(data)

    report = analyze_file(artifact)

    assert report["status"] == "malformed"
    assert report["kind"] == "pe_candidate"
    assert report["error"] == "invalid_pe"
    assert report["pe"] is None
    assert report["hashes"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert "private" not in json.dumps(report)


def test_parser_warnings_are_not_clean_results(artifact_dir: Path, pe_image: bytearray) -> None:
    struct.pack_into("<I", pe_image, _SECTION_HEADER + 36, 0xE0000040)
    artifact = artifact_dir / "warning.bin"
    artifact.write_bytes(pe_image)

    report = analyze_file(artifact)

    assert report["status"] == "warning"
    assert report["kind"] == "pe"
    assert report["pe"]["parser_warning_count"] > 0
    assert "Suspicious flags" not in json.dumps(report)


def test_size_limit_allows_boundary_but_rejects_oversize(artifact_dir: Path) -> None:
    artifact = artifact_dir / "sample.bin"
    artifact.write_bytes(b"0123456789")

    assert analyze_file(artifact, max_bytes=10)["status"] == "ok"
    report = analyze_file(artifact, max_bytes=9)

    assert report["status"] == "rejected"
    assert report["error"] == "size_limit_exceeded"
    assert report["size_bytes"] == 10
    assert report["hashes"] is None
    assert report["entropy_bits_per_byte"] is None
    assert report["pe"] is None


def test_zero_byte_limit_accepts_empty_file(artifact_dir: Path) -> None:
    artifact = artifact_dir / "empty"
    artifact.touch()

    report = analyze_file(artifact, max_bytes=0)

    assert report["status"] == "ok"
    assert report["hashes"]["sha256"] == hashlib.sha256(b"").hexdigest()
    assert report["entropy_bits_per_byte"] == 0.0
    with pytest.raises(ValueError, match="max_bytes"):
        analyze_file(artifact, max_bytes=-1)


def test_rejects_directory_and_sanitizes_missing_file_error(artifact_dir: Path) -> None:
    directory_report = analyze_file(artifact_dir)
    assert directory_report["status"] == "rejected"
    assert directory_report["error"] == "not_regular_file"

    artifact = artifact_dir / "private-missing.bin"
    missing_report = analyze_file(artifact)
    assert missing_report["status"] == "error"
    assert missing_report["error"] == "read_failed"
    assert missing_report["hashes"] is None
    assert artifact.name not in json.dumps(missing_report)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO creation is unavailable")
def test_rejects_fifo(artifact_dir: Path) -> None:
    artifact = artifact_dir / "pipe"
    os.mkfifo(artifact)

    report = analyze_file(artifact)

    assert report["status"] == "rejected"
    assert report["error"] == "not_regular_file"
    assert report["hashes"] is None


@pytest.mark.parametrize("link_to_directory", [False, True])
def test_rejects_symlinks(artifact_dir: Path, link_to_directory: bool) -> None:
    target = artifact_dir / "sample.bin"
    target.write_bytes(b"text")
    alias = artifact_dir / "alias"
    try:
        alias.symlink_to(target.parent if link_to_directory else target, link_to_directory)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EPERM, errno.ENOTSUP} or (
            os.name == "nt" and getattr(exc, "winerror", None) == 1314
        ):
            pytest.skip("symlink creation is unavailable")
        raise

    report = analyze_file(alias / target.name if link_to_directory else alias)

    assert report["status"] == "rejected"
    assert report["error"] == "unsafe_path"
    assert report["hashes"] is None


@pytest.mark.skipif(os.name != "nt", reason="NTFS junctions are specific to Windows")
def test_rejects_directory_junction_without_requiring_symlink_privilege(artifact_dir: Path):
    directory = artifact_dir / "target"
    directory.mkdir()
    (directory / "sample.bin").write_bytes(b"text")
    junction = artifact_dir / "junction"
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/j", "junction", "target"],
        cwd=artifact_dir, capture_output=True, check=True,
    )
    try:
        report = analyze_file(junction / "sample.bin")
        assert report["status"] == "rejected"
        assert report["error"] == "unsafe_path"
        assert report["hashes"] is None
    finally:
        junction.rmdir()
