import torch
import torch.nn as nn
import torch.optim as optim
import time
import json
import os
from tqdm import tqdm
from model import Encoder, ProtoSoftmaxLayer
from data_loader import get_data_loader
from sampler import data_sampler
from transformers import AutoTokenizer
from config import get_config
import logging
from pathlib import Path
from utils import set_seed, select_data, get_proto, set_lora_scaling, process_uncertainty,batch_inference, relation_description
import warnings
warnings.filterwarnings("ignore", message="MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization")
default_print = "\033[0m"
blue_print = "\033[1;34;40m"
yellow_print = "\033[1;33;40m"
green_print = "\033[1;32;40m"

def evaluate(config, test_data, seen_relations, rel2id,id2rel, model = None,encoder=None):
    encoder.eval()
    model.eval()
    num = len(test_data)
    data_loader = get_data_loader(config, test_data, batch_size=8)
    collected_hard_strings = []
    collected_hard_true_rels = []
    collected_hard_cand_rel = []
    collected_hard_cand_rel_des = []
    correct = 0
    rel_des = relation_description(config)
    with torch.no_grad():
        seen_relation_ids = [rel2id[rel] for rel in seen_relations]
        for _, (_, raw_labels, sentences, strings) in enumerate(data_loader):
            sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
            rep = encoder(sentences)
            logits = model.get_mem_feature(rep)
            labels = torch.tensor([seen_relation_ids.index(i.item()) for i in raw_labels]).long()
            hard_rels, easy_mask = process_uncertainty(config, logits, config.alpha, id2rel, seen_relation_ids)
            predicts = logits.max(dim=-1)[1]
            easy_predicts = predicts[easy_mask].cpu()
            easy_labels = labels[easy_mask].cpu()
            correct += (easy_predicts == easy_labels).sum().item()
            if hard_rels:
                hard_true_labels = raw_labels[~easy_mask]
                hard_true_rels = [id2rel[i] for i in hard_true_labels.tolist()]
                hard_strings = [s for s, easy in zip(strings, easy_mask) if not easy]
                rel_des_list = [[f"{rel_des[rel][0]}：{rel_des[rel][1]}" for rel in sub_rel] for sub_rel in hard_rels]
                cand_rels = [[f"{rel_des[rel][0]}" for rel in sub_rel] for sub_rel in hard_rels]
                hard_true_rels = [f"{rel_des[rel][0]}" for rel in hard_true_rels]
                collected_hard_strings.extend(hard_strings)
                collected_hard_true_rels.extend(hard_true_rels)
                collected_hard_cand_rel.extend(cand_rels)
                collected_hard_cand_rel_des.extend(rel_des_list)
        if collected_hard_strings:
            sum = batch_inference(
                config,
                collected_hard_strings,
                collected_hard_true_rels,
                collected_hard_cand_rel,
                collected_hard_cand_rel_des,
                encoder.encoder,
                tokenizer,
                max_new_tokens=40
            )
            correct += sum
    accuracy = correct / num
    print(f"{green_print}Accuracy: {accuracy * 100:.2f}%{default_print}")

    return accuracy

def Init_Training(config, model, sentence_encoder,train_set, rel2id,seen_relations):
    data_loader = get_data_loader(config, train_set, shuffle=True)
    model.train()
    sentence_encoder.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {'params': sentence_encoder.parameters(), 'lr': config.encoder_lr},
        {'params': model.parameters(), 'lr': config.classifier_lr}
    ])
    seen_relation_ids = [rel2id[rel] for rel in seen_relations]
    for _ in range(config.initial_epochs):
        for step, (_, labels, sentences, strings) in enumerate(tqdm(data_loader)):
            model.zero_grad()
            sentence_encoder.zero_grad()
            sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
            rep = sentence_encoder(sentences)
            logits, _= model(rep)
            labels = torch.tensor([seen_relation_ids.index(i.item()) for i in labels]).long()
            labels = labels.to(config.device)
            max_label = labels.max().item()
            num_classes = logits.shape[1]
            if max_label >= num_classes:
                raise ValueError(f"The label value {max_label} exceeds the number of model classes {num_classes}")
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(sentence_encoder.parameters(), config.max_grad_norm)
            optimizer.step()
    torch.cuda.empty_cache()
    return model,sentence_encoder


def Reply_Training(config, model, sentence_encoder,train_dic, rel2id,seen_relations):
    train_data = []
    model.train()
    sentence_encoder.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {'params': sentence_encoder.parameters(), 'lr': config.encoder_lr},
        {'params': model.parameters(), 'lr': config.classifier_lr}
    ], betas=(0.85, 0.99))
    seen_relation_ids = [rel2id[rel] for rel in seen_relations]
    for rel in train_dic:
        train_data += train_dic[rel]
    data_loader = get_data_loader(config, train_data, shuffle=True)
    for i in range(config.reply_epochs):
        for step, (_, labels, sentences, _) in enumerate(tqdm(data_loader)):
            model.zero_grad()
            sentence_encoder.zero_grad()
            sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
            rep = sentence_encoder(sentences)
            logits, _ = model(rep)
            labels = torch.tensor([seen_relation_ids.index(i.item()) for i in labels]).long()
            labels = labels.to(config.device)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(sentence_encoder.parameters(), config.max_grad_norm)
            optimizer.step()
    torch.cuda.empty_cache()

    return model,sentence_encoder

if __name__ == '__main__':
    config = get_config()
    config.exp_name = f'{config.task_name}'

    if not os.path.exists(f'reps/{config.exp_name}'):
        os.mkdir(f'reps/{config.exp_name}')
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    entity_special_tokens = {
        "additional_special_tokens": ["[E11]", "[E12]", "[E21]", "[E22]","[REL]"]
    }
    tokenizer.add_special_tokens(entity_special_tokens)
    tokenizer.pad_token = tokenizer.eos_token

    test_total_record = []
    pid2name = json.load(open('data/pid2name.json', 'r')) if config.task_name.lower() == 'fewrel' else {}
    start_time = time.time()
    for rounds in range(config.total_rounds):
        if not os.path.exists(f'reps/{config.exp_name}/{rounds}'):
            os.mkdir(f'reps/{config.exp_name}/{rounds}')

        test_cur = []
        test_total = []
        set_seed(config.seed + rounds * 100)
        sampler = data_sampler(config=config, seed=config.seed + rounds * 100, tokenizer=tokenizer)
        id2rel = sampler.id2rel
        rel2id = sampler.rel2id
        encoder = Encoder(config=config,tokenizer = tokenizer).to(config.device)
        model = ProtoSoftmaxLayer(config=config, num_classes=len(sampler.id2rel)).to(config.device)
        memorized_samples = {}
        memorized_samples_count = {}
        memorized_data = []

        for task_id, (training_data, valid_data, test_data, current_relations, historic_test_data,seen_relations) in enumerate(sampler):
            train_data_for_initial = []
            for relation in current_relations:
                train_data_for_initial += training_data[relation]
            print(f"{yellow_print}Training and Reply task {task_id + 1}, relation set {current_relations}.{default_print}")
            model, encoder = Init_Training(config, model, encoder,train_data_for_initial, rel2id, seen_relations)
            for relation in current_relations:
                memorized_samples[relation], memorized_samples_count[relation]= select_data(config, encoder, training_data[relation])
            model ,encoder= Reply_Training(config, model, encoder,memorized_samples,rel2id,seen_relations)
            print(f"{yellow_print}[Evaluation] Task {task_id + 1} in progress{default_print}")
            protos4eval = []
            for relation in seen_relations:
                proto = get_proto(config, encoder, memorized_samples[relation], memorized_samples_count[relation])
                proto = proto / proto.norm()
                protos4eval.append(proto)
            protos4eval = torch.cat(protos4eval, dim=0).detach()
            model.set_memorized_prototypes(protos4eval)
            test_data = []
            for relation in seen_relations:
                test_data += historic_test_data[relation]
            set_lora_scaling(encoder.encoder, alpha=26, r=16)
            total_acc = evaluate(config, test_data, seen_relations, rel2id,id2rel, model=model, encoder=encoder)
            set_lora_scaling(encoder.encoder, alpha=32, r=16)
            test_total.append(total_acc)
            torch.cuda.empty_cache()

        test_total_record.append(test_total)
        average_history_accuracy = sum(test_total) / len(test_total) if test_total else 0
        torch.cuda.empty_cache()
    print(f"{yellow_print}==========================================================================================final result==========================================================================================================================================={default_print}")
    end_time = time.time()
    elapsed_time = end_time - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    test_total_record = torch.tensor(test_total_record)
    test_total_record = torch.mean(test_total_record, dim=0)
    final_average = torch.mean(test_total_record).item()
    print(f"[Evaluation] All Test Records Mean: {test_total_record.tolist()}")
    print(f'Final average: {final_average}')
    print(f"running time：{minutes} mins {seconds} seconds")


