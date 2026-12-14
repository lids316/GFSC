import random
import re
from sklearn.cluster import KMeans
from typing import Any
import numpy as np
from torch import nn
from data_loader import get_data_loader
import copy
import torch
import json
import os
import torch.nn.functional as F
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def select_data(config: Any, encoder: nn.Module, sample_set: list,
                select_num: int = None) -> list:
    data_loader = get_data_loader(config, sample_set, shuffle=False, drop_last=False, batch_size=1)
    features = []
    encoder.eval()
    for step, (_, _, tokens, _) in enumerate(data_loader):
        tokens = tokens.to(config.device)
        with torch.no_grad():
            try:
                feature = encoder(tokens).rel_hidden_states.cpu()
            except:
                feature = encoder(tokens).cpu()
        feature_np = feature.float().numpy()
        features.append(feature_np)
    features = np.concatenate(features)
    if select_num is None:
        num_clusters = min(config.memory_size, len(sample_set))
    else:
        num_clusters = min(select_num, len(sample_set))
    kmeans = KMeans(n_clusters=num_clusters, random_state=0)
    distances = kmeans.fit_transform(features)

    count = []
    labels = kmeans.labels_
    for k in range(num_clusters):
        cluster_count = np.sum(labels == k)
        count.append(cluster_count)
    total = sum(count)
    count_normal = [x / total for x in count]
    selected_samples = []

    for k in range(num_clusters):
        sel_index = np.argmin(distances[:, k])
        instance = sample_set[sel_index]
        selected_samples.append(instance)
    return [selected_samples, count_normal]

def get_proto(config: Any, encoder: nn.Module, memory_set: list, count:list) -> torch.Tensor:
    data_loader = get_data_loader(config, memory_set, shuffle=False, drop_last=False, batch_size=1)
    features = []
    encoder.eval()
    for _, (_, _, tokens, _) in enumerate(data_loader):
        tokens = torch.stack([x.to(config.device) for x in tokens], dim=0)
        with torch.no_grad():
            rep = encoder(tokens)
        features.append(rep)
        features = [x / x.norm() for x in features]
    features = torch.cat(features, dim=0)
    device = features.device
    count_tensor = torch.tensor(count, dtype=features.dtype, device=device).view(-1, 1)
    features = features * count_tensor
    proto = torch.sum(features, dim=0, keepdim=True)
    return proto


def set_lora_scaling(model, alpha, r):
    scale = alpha / r
    for module in model.modules():
        if hasattr(module, "scaling") and isinstance(module.scaling, dict):
            for adapter_name in module.scaling:
                module.scaling[adapter_name] = scale


def process_uncertainty(config, logits, alpha, id2rel, seen_relation_ids):
    max_vals, _ = torch.max(logits, dim=1, keepdim=True)
    rel_logits = logits / (max_vals + 1e-12)
    count_over_threshold = (rel_logits >= alpha).sum(dim=1)
    mask = count_over_threshold > 1
    easy_mask = ~mask
    low_confidence_rows = torch.where(mask)[0]
    cand_rels = []
    if len(low_confidence_rows) > 0:
        for row_idx in low_confidence_rows:
            row_rel_scores = rel_logits[row_idx]
            candidate_indices = torch.where(row_rel_scores >= (alpha-0.05))[0]
            candidate_logits = logits[row_idx, candidate_indices]
            sorted_sub_indices = torch.argsort(candidate_logits, descending=True)
            final_indices = candidate_indices[sorted_sub_indices]
            rel_names = []
            for idx in final_indices:
                raw_rel_id = seen_relation_ids[idx.item()]
                rel_names.append(id2rel[raw_rel_id])
            cand_rels.append(rel_names)
    return cand_rels, easy_mask.cpu()

def clean(text):
    if '\n\n' in text:
        part = text.split('\n\n')[0]
    else:
        part = text
    start = part.find('{')
    end = part.find('}', start)
    if start == -1 or end == -1:
        return part
    return part[start:end + 1]


def entity_prompt(sentence):
    e11_start = sentence.find("[E11]")
    e12_start = sentence.find("[E12]")
    e21_start = sentence.find("[E21]")
    e22_start = sentence.find("[E22]")
    head = sentence[e11_start + len("[E11]"):e12_start].strip()
    tail = sentence[e21_start + len("[E21]"):e22_start].strip()
    sentence = sentence.replace("[E11]", "").replace("[E12]", "").replace("[E21]", "").replace("[E22]", "")
    with open('prompt/entity_explanation.md', 'r', encoding='utf-8') as file:
        prompt_template = file.read()
    prompt = prompt_template.replace("{context}", sentence)
    prompt_head = prompt.replace("{entity}", head)
    prompt_tail = prompt.replace("{entity}", tail)
    return [head,prompt_head], [tail,prompt_tail]

def entity_explanations(entities, model, tokenizer, max_new_tokens=40):
    inputs = tokenizer(entities, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id
        )
    input_len = inputs.input_ids.shape[-1]
    new_tokens = outputs[:, input_len:]
    raw_results = tokenizer.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    cleaned_results = [clean(res) for res in raw_results]
    return cleaned_results

def relation_prompt(sentence, head,head_explanation,tail,tail_explanation,relation_list, relation_description):
    with open('prompt/relation_extraction.md', 'r', encoding='utf-8') as file:
        prompt_template = file.read()
    prompt = prompt_template.replace("{context}", sentence)
    prompt = prompt.replace("{head_entity}", head).replace("head_explanation",head_explanation).replace("{tail_entity}", tail).replace("tail_explanation",tail_explanation).replace("{relation_list}", json.dumps(relation_list)).replace("{relation_description}", json.dumps(relation_description))
    return prompt

def relation_inference(prompt,model,tokenizer,max_new_tokens=20):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id
        )
    input_len = inputs.input_ids.shape[-1]
    new_tokens = outputs[:, input_len:]
    results = tokenizer.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return results

def relation_description(config):
    result = {}
    file = "prompt/{}_description.txt".format(config.task_name)
    with open(file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            parts = line.split('\t')
            if len(parts) >= 3:
                key = parts[0]
                value = [parts[1], parts[2]]
                result[key] = value
    if config.task_name == "Tacred":
        for key, value in result.items():
            value[0] = key

    return result
def get_result(result, label):
    if label in result:
        return 1
    else:
        return 0
def batch_inference(config, sentences, error_relations, relation_list, re_des_list, model, tokenizer, max_new_tokens=20):
    sum = 0
    tokenizer.padding_side = 'left'
    for s, r, lst, re_des  in zip(sentences, error_relations, relation_list, re_des_list):
        formatted_heads, formatted_tails = entity_prompt(s)
        exp = entity_explanations([formatted_heads[1],formatted_tails[1]], model, tokenizer, max_new_tokens=max_new_tokens)
        head_explanation = exp[0]
        tail_explanation = exp[1]
        prompt = relation_prompt(s, formatted_heads[0], head_explanation, formatted_tails[0], tail_explanation, lst, re_des)
        results = relation_inference(prompt,model,tokenizer,)
        x = get_result(results[0], r)
        sum += x
    tokenizer.padding_side = 'right'
    return sum


