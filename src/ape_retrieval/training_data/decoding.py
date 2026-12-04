"""FP32 question-blind decoding and CUDA device measurements."""

import subprocess
import time

import torch
from transformers import AutoModelForSeq2SeqLM, StoppingCriteria

from ape_retrieval.supportqa import parse_decomposition, text_hash
from ape_retrieval.training_data.split_verify import require


def device_snapshot(device):
    free, total = torch.cuda.mem_get_info(device)
    nvml = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,uuid,memory.total,memory.free,memory.used,driver_version',
         '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=8)
    name, uuid, dedicated, nvml_free, used, driver = [value.strip() for value in nvml.stdout.strip().split(',')]
    require(name == torch.cuda.get_device_name(device), 'Unexpected CUDA/NVML GPU mapping')
    return {'name': name, 'uuid': uuid, 'driver': driver, 'cuda_runtime': torch.version.cuda,
            'dedicated_vram_mib': int(dedicated), 'nvml_free_vram_mib': int(nvml_free),
            'nvml_used_vram_mib': int(used), 'cuda_visible_total_bytes': total, 'cuda_free_bytes': free}


def load_model(identity, device):
    model = AutoModelForSeq2SeqLM.from_pretrained(
        identity['propositionizer']['directory'], local_files_only=True,
        dtype=torch.float32).eval().requires_grad_(False).to(device)
    require(all(parameter.device == device and parameter.dtype == torch.float32 for parameter in model.parameters()),
            'Unexpected device or dtype in loaded Propositionizer')
    return model


class StopBeforeCompletion(StoppingCriteria):
    def __init__(self, guard):
        self.guard = guard

    def __call__(self, input_ids, scores, **kwargs):
        return self.guard()


def decode(model, tokenizer, doc, identity, device, guard):
    if guard():
        raise InterruptedError('Generation stopped before starting the next context')
    spec = identity['propositionizer']
    text = spec['input_template'].format(context=doc['document'])
    inputs = tokenizer(text, return_tensors='pt', truncation=False)
    require(inputs.input_ids.shape[1] <= spec['max_input_tokens'], 'Input exceeds the frozen token limit')
    input_ids = inputs.input_ids[0].tolist()
    inputs = inputs.to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=spec['max_new_tokens'],
                                do_sample=spec['do_sample'], num_beams=spec['num_beams'],
                                stopping_criteria=[StopBeforeCompletion(guard)])[0].cpu().tolist()
    seconds = time.perf_counter() - started
    new_tokens = tokens[1:]
    eos = tokenizer.eos_token_id in new_tokens
    if not eos and guard():
        raise InterruptedError('Generation stopped before EOS; interrupted output was not committed')
    cap = len(new_tokens) >= spec['max_new_tokens']
    raw = tokenizer.decode(tokens, skip_special_tokens=True)
    parsed = parse_decomposition(raw, eos, cap)
    return {'document_id': doc['document_id'], 'context_sha256': doc['context_sha256'],
            'spec': spec, 'input_text': text, 'input_tokens': input_ids, 'output_token_ids': tokens,
            'raw_output': raw, 'output_sha256': text_hash(raw), 'seconds': seconds,
            'generated_tokens': len(new_tokens), 'annotation_status': 'automatic_draft',
            'reference_n_atoms': len(parsed['reference_propositions']), **parsed}


