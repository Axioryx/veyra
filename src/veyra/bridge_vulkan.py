"""Run the prepared local llama.cpp models serially under matched Vulkan settings."""

import asyncio
import ctypes
import re
import socket
import subprocess
import sys
from ctypes import wintypes
from hashlib import file_digest
from pathlib import Path
from time import sleep

import httpx

from .bridge_runner import VERIFIER_ONLY_MODES, run_bridge
from .bridge_suite import load_cases, write_new_json
from .llm import ModelConfig

ADAPTERS = {
    'qwen35-4b': None,
    'veyra-v5': 'state-sft-v5/kaggle/veyra_boundaries_adapter-f32.gguf',
    'veyra-v6-pilot': 'v6/kaggle/veyra_curriculum_pilot-f32.gguf',
    'veyra-v6-full': 'v6/kaggle/full/veyra_curriculum_full-f32.gguf',
}


class _ProcessCounters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('peak_working_set', 'working_set', 'peak_paged',
                                           'paged', 'peak_nonpaged', 'nonpaged', 'page', 'peak_page')
    ]


def _peak_working_set_mb(process: subprocess.Popen) -> float | None:
    counts = _ProcessCounters(cb=ctypes.sizeof(_ProcessCounters))
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(process._handle)),
                                                   ctypes.byref(counts), counts.cb)
    return round(counts.peak_working_set / (1024**2), 1) if ok else None


def _wait_for_model(process: subprocess.Popen, origin: str, adapter: Path | None) -> None:
    with httpx.Client(trust_env=False, timeout=2) as client:
        for _ in range(90):
            if process.poll() is not None:
                raise ValueError('llama.cpp exited before readiness; see its local log.')
            try:
                if client.get(f'{origin}/health').is_success:
                    break
            except httpx.HTTPError:
                pass
            sleep(1)
        else:
            raise ValueError('Timed out waiting for llama.cpp to load the local model.')
        loaded = client.get(f'{origin}/lora-adapters')
        adapters = loaded.json() if loaded.is_success else None
        if (not isinstance(adapters, list) or len(adapters) != int(adapter is not None)
                or any(row['scale'] != 1 for row in adapters)):
            raise ValueError('llama.cpp reports an unexpected adapter or scale.')


def run_vulkan(suite: Path, output: Path, models: list[str], task_ids: list[str], *,
               assets: Path, split: str, modes: list[str], repair: bool,
               v7_adapter: Path | None = None) -> None:
    """Run a local matched sample. No downloads, updates, or external inference."""
    if output.exists():
        raise FileExistsError(output)
    choices = {**ADAPTERS, 'veyra-v7': v7_adapter}
    if not models or len(models) != len(set(models)) or not set(models) <= choices.keys():
        raise ValueError('Choose distinct model aliases from the local bridge configurations.')
    freeze, cases = load_cases(suite, split)
    requested = set(task_ids)
    cases = [case for case in cases if case.task.id in requested]
    if not cases or {case.task.id for case in cases} != requested:
        raise ValueError('Specify existing task IDs in the requested split.')
    metadata = {'suite_challenge': freeze['challenge'], 'split': split,
                'tasks': [case.task.id for case in cases]}
    if modes and VERIFIER_ONLY_MODES.issuperset(modes):
        evaluation = asyncio.run(run_bridge(cases, modes=modes, repair=repair))
        output.mkdir(parents=True)
        write_new_json(output / 'verifier.json', {
            **metadata, 'evaluation': evaluation, 'requested_models': models,
            'server_arguments': [], 'device': None, 'adapter_sha256': None,
        })
        print('Verifier-only evaluation; no Vulkan server or model started.', flush=True)
        return

    if sys.platform != 'win32':
        raise ValueError('The prepared Radeon llama.cpp launcher targets Windows.')
    exe = assets / 'local-model/llama-b12977-vulkan/llama-server.exe'
    base = assets / 'local-model/Qwen3.5-4B-Q4_K_M.gguf'
    if not exe.is_file() or not base.is_file():
        raise ValueError('Local Vulkan server and Qwen3.5-4B GGUF must already be installed.')
    output.mkdir(parents=True)
    for model in models:
        value = choices[model]
        adapter = value if isinstance(value, Path) else assets / value if value is not None else None
        if ((model != 'qwen35-4b' and adapter is None)
                or (adapter is not None and not adapter.is_file())):
            write_new_json(output / f'{model}.json', {'model': model, 'status': 'not_run',
                                                     'reason': 'No local adapter GGUF available.'})
            continue
        digest = None
        if adapter is not None:
            with adapter.open('rb') as file:
                digest = file_digest(file, 'sha256').hexdigest()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        origin = f'http://127.0.0.1:{port}'
        # Keep each prompt dispatch small; the Radeon lost its Vulkan device during large prefill.
        args = [str(exe.resolve()), '-m', str(base.resolve()), '--alias', model,
                '--device', 'Vulkan0', '-ngl', '99', '-c', '4096', '-np', '1',
                '-b', '128', '-ub', '64',
                '--reasoning', 'off', '--host', '127.0.0.1', '--port', str(port),
                '--no-ui', '--no-context-shift', '--cache-ram', '0', '-lv', '4']
        if adapter is not None:
            args.extend(('--lora', str(adapter.resolve())))
        log = output / f'{model}.log'
        print(f'Starting {model}', flush=True)
        with log.open('xb') as stream:
            process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, shell=False)
            try:
                _wait_for_model(process, origin, adapter)
                text = log.read_text(encoding='utf-8', errors='replace')
                if ('offloaded 33/33 layers to GPU' not in text
                        or not re.search(r'Vulkan0.*AMD Radeon', text)):
                    raise ValueError('The requested Radeon Vulkan device or full offload was not verified.')
                config = ModelConfig(provider='openai', base_url=origin, model=model,
                                     context_length=4096, max_output_tokens=768, timeout=180)
                evaluation = asyncio.run(run_bridge(cases, config, modes=modes, repair=repair))
                write_new_json(output / f'{model}.json', {
                    **metadata, 'evaluation': evaluation,
                    'server_arguments': args, 'device': 'Radeon Vulkan0; 33/33 layers',
                    'adapter_sha256': digest,
                    'peak_process_working_set_mib': _peak_working_set_mb(process),
                    'memory_limit': 'Windows process working set; excludes some shared GPU allocations.',
                })
                for mode, scores in evaluation['modes'].items():
                    stages = ', '.join(f'{key} {scores[key]["status"]}'
                                       for key in ('blind', 'repair', 'assisted') if key in scores)
                    print(f'Measured {model} {mode}: {stages}', flush=True)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)
