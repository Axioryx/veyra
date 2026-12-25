"""Measure a prepared bridge package with a previously saved pinned Qwen tokenizer."""

import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from transformers import PreTrainedTokenizerFast


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package', type=Path)
    cli.add_argument('tokenizer_archive', type=Path)
    args = cli.parse_args()
    book = json.loads((args.package / 'veyra_bridge_qlora.ipynb').read_bytes())
    settings = next(''.join(c['source']) for c in book['cells'] if c['id'] == 'settings-and-encoding')
    wanted = {'MAX_LENGTH', 'ACCUMULATION', 'EPOCHS'}
    values = {stmt.targets[0].id: ast.literal_eval(stmt.value)
              for stmt in ast.parse(settings).body if isinstance(stmt, ast.Assign)
              and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
              and stmt.targets[0].id in wanted}
    splits = {}
    with ZipFile(args.package / 'veyra_bridge_inputs.zip') as source:
        if len(source.infolist()) != 3 or set(source.namelist()) != {
            'manifest.json', 'train.jsonl', 'validation.jsonl',
        } or any(z.file_size > 12 * 1024 * 1024 for z in source.infolist()):
            raise ValueError('Unexpected package archive members or sizes.')
        raw = source.read('manifest.json')
        if sha256(raw).hexdigest() != book['metadata']['veyra_bridge']['manifest_sha256']:
            raise ValueError('Notebook and corpus have different manifest pins.')
        manifest = json.loads(raw)
        for split in ('train', 'validation'):
            raw = source.read(f'{split}.jsonl')
            if sha256(raw).hexdigest() != manifest[split]['sha256']:
                raise ValueError(f'Hash mismatch for {split}.')
            splits[split] = [json.loads(line) for line in raw.splitlines()]
    limit, accumulation, epochs = (values[key] for key in ('MAX_LENGTH', 'ACCUMULATION', 'EPOCHS'))
    updates = epochs * ((len(splits['train']) + accumulation - 1) // accumulation)
    if (updates != manifest['updates'] or limit != manifest['context']
            or accumulation != manifest['accumulation'] or epochs != manifest['epochs']):
        raise ValueError('Notebook schedules a different update count than the package manifest.')
    with TemporaryDirectory(prefix='veyra-tokenizer-') as tmp, ZipFile(args.tokenizer_archive) as z:
        # Read only known tokenizer files, never unpack arbitrary ZIP members.
        for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
            if z.getinfo(name).file_size > 32 * 1024 * 1024:
                raise ValueError('Unexpected tokenizer archive member size.')
        config = json.loads(z.read('tokenizer_config.json'))
        template = z.read('chat_template.jinja').decode('utf-8')
        tokenizer_file = Path(tmp) / 'tokenizer.json'
        tokenizer_file.write_bytes(z.read('tokenizer.json'))
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file),
                                            eos_token=config['eos_token'], chat_template=template)
        result = {'updates': updates, 'context_limit': limit}
        for split, rows in splits.items():
            lengths = []
            for row in rows:
                messages = row['messages']
                prompt = tokenizer.apply_chat_template(messages[:2], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
                answer = messages[2]['content'] + tokenizer.eos_token
                lengths.append(sum(len(tokenizer.encode(text, add_special_tokens=False))
                                   for text in (prompt, answer)))
            if max(lengths) > limit:
                raise ValueError(f'{split} contains examples exceeding the context limit.')
            result[split] = {'rows': len(rows), 'max_tokens': max(lengths),
                             'mean_tokens': round(sum(lengths) / len(lengths), 1)}
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
