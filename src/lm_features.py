import re
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

word_pattern = re.compile(r"\S+")


def get_word_spans(text):
    return [(m.group(), m.start(), m.end()) for m in word_pattern.finditer(text)]


def shannon_entropy_from_log_probs(log_probs):
    probs = torch.exp(log_probs)
    return -(probs * log_probs).sum().item()


def renyi_entropy_alpha_half_from_log_probs(log_probs):
    return (2.0 * torch.logsumexp(0.5 * log_probs, dim=-1)).item()


def get_bow_token_ids(tokenizer):
    vocab = tokenizer.get_vocab()
    id_to_token = {idx: tok for tok, idx in vocab.items()}
    special_ids = set(tokenizer.all_special_ids)

    def is_beginning_of_word_token(token_id):
        text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        if text is None:
            return False
        if not text.startswith(" "):
            return False
        if text.strip() == "":
            return False
        return True

    bow_token_ids = [
        tid for tid in sorted(id_to_token)
        if tid not in special_ids and is_beginning_of_word_token(tid)
    ]
    return bow_token_ids


@torch.no_grad()
def compute_word_surprisals_chunked(
    paragraph_text,
    tokenizer,
    model,
    device,
    stride=32,
    feature_name="surprisal",
):
    max_len = tokenizer.model_max_length
    if max_len is None or max_len > 100000:
        max_len = 128

    enc = tokenizer(
        paragraph_text,
        return_tensors=None,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_len,
        stride=stride,
        add_special_tokens=True,
    )

    word_spans = get_word_spans(paragraph_text)
    token_surprisal_by_offset = {}

    for w in range(len(enc["input_ids"])):
        input_ids = torch.tensor([enc["input_ids"][w]], device=device)
        attention_mask = torch.tensor([enc["attention_mask"][w]], device=device)
        offsets = enc["offset_mapping"][w]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        target_ids = input_ids[:, 1:]

        token_log_probs = (
            log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1))
            .squeeze(-1)
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )

        pred_offsets = offsets[1:]

        for i, (tok_start, tok_end) in enumerate(pred_offsets):
            if tok_start == tok_end == 0:
                continue
            key = (tok_start, tok_end)
            if key not in token_surprisal_by_offset:
                token_surprisal_by_offset[key] = float(-token_log_probs[i])

    rows = []
    col_name = f"{feature_name}_surprisal"

    for word_idx, (word, w_start, w_end) in enumerate(word_spans, start=1):
        s = 0.0
        for (tok_start, tok_end), tok_surprisal in token_surprisal_by_offset.items():
            if (tok_start < w_end) and (tok_end > w_start):
                s += tok_surprisal

        rows.append({
            "IA_ID": word_idx,
            "word_from_text": word,
            col_name: s,
        })

    return pd.DataFrame(rows)


@torch.no_grad()
def compute_word_uncertainty_chunked(
    paragraph_text,
    tokenizer,
    model,
    device,
    stride=32,
    feature_prefix="babyllama",
):
    max_len = tokenizer.model_max_length
    if max_len is None or max_len > 100000:
        max_len = 128

    enc = tokenizer(
        paragraph_text,
        return_tensors=None,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_len,
        stride=stride,
        add_special_tokens=True,
    )

    word_spans = get_word_spans(paragraph_text)
    token_entropy_by_offset = {}
    token_renyi_by_offset = {}

    for w in range(len(enc["input_ids"])):
        input_ids = torch.tensor([enc["input_ids"][w]], device=device)
        attention_mask = torch.tensor([enc["attention_mask"][w]], device=device)
        offsets = enc["offset_mapping"][w]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        next_token_log_probs = F.log_softmax(logits[:, :-1, :], dim=-1).squeeze(0)
        pred_offsets = offsets[1:]

        for i, (tok_start, tok_end) in enumerate(pred_offsets):
            if tok_start == tok_end == 0:
                continue

            key = (tok_start, tok_end)
            if key not in token_entropy_by_offset:
                lp = next_token_log_probs[i]
                token_entropy_by_offset[key] = shannon_entropy_from_log_probs(lp)
                token_renyi_by_offset[key] = renyi_entropy_alpha_half_from_log_probs(lp)

    rows = []
    entropy_col = f"{feature_prefix}_entropy"
    renyi_col = f"{feature_prefix}_renyi_0_5"

    for word_idx, (word, w_start, w_end) in enumerate(word_spans, start=1):
        word_entropy = 0.0
        word_renyi = 0.0

        for (tok_start, tok_end), ent in token_entropy_by_offset.items():
            if (tok_start < w_end) and (tok_end > w_start):
                word_entropy += ent
                word_renyi += token_renyi_by_offset[(tok_start, tok_end)]

        rows.append({
            "IA_ID": word_idx,
            "word_from_text": word,
            entropy_col: word_entropy,
            renyi_col: word_renyi,
        })

    return pd.DataFrame(rows)


@torch.no_grad()
def compute_word_surprisals_fixed_chunked(
    paragraph_text,
    tokenizer,
    model,
    device,
    bow_token_ids,
    stride=32,
    feature_prefix="babyllama",
):
    max_len = tokenizer.model_max_length
    if max_len is None or max_len > 100000:
        max_len = 128

    enc = tokenizer(
        paragraph_text,
        return_tensors=None,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_len,
        stride=stride,
        add_special_tokens=True,
    )

    word_spans = get_word_spans(paragraph_text)
    token_info = {}
    bow_token_ids_t = torch.tensor(bow_token_ids, device=device)

    for w in range(len(enc["input_ids"])):
        input_ids = torch.tensor([enc["input_ids"][w]], device=device)
        attention_mask = torch.tensor([enc["attention_mask"][w]], device=device)
        offsets = enc["offset_mapping"][w]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1).squeeze(0)
        target_ids = input_ids[:, 1:].squeeze(0)
        pred_offsets = offsets[1:]

        token_log_probs = log_probs.gather(
            dim=-1,
            index=target_ids.unsqueeze(-1)
        ).squeeze(-1)

        bow_mass = torch.exp(torch.logsumexp(log_probs[:, bow_token_ids_t], dim=-1))

        for i, (tok_start, tok_end) in enumerate(pred_offsets):
            if tok_start == tok_end == 0:
                continue

            key = (tok_start, tok_end)
            if key not in token_info:
                token_info[key] = {
                    "token_surprisal": float(-token_log_probs[i].item()),
                    "bow_mass_at_this_step": float(bow_mass[i].item()),
                }

    rows = []
    vanilla_col = f"{feature_prefix}_surprisal_vanilla"
    fixed_col = f"{feature_prefix}_surprisal_fixed"

    for word_idx, (word, w_start, w_end) in enumerate(word_spans, start=1):
        word_token_keys = sorted([
            key for key in token_info.keys()
            if (key[0] < w_end) and (key[1] > w_start)
        ])

        if len(word_token_keys) == 0:
            rows.append({
                "IA_ID": word_idx,
                "word_from_text": word,
                vanilla_col: np.nan,
                fixed_col: np.nan,
                "bow_mass_before": np.nan,
                "bow_mass_after": np.nan,
            })
            continue

        vanilla_surprisal = sum(token_info[key]["token_surprisal"] for key in word_token_keys)

        first_key = word_token_keys[0]
        bow_mass_before = token_info[first_key]["bow_mass_at_this_step"]

        next_token_keys = sorted([
            key for key in token_info.keys()
            if key[0] >= w_end
        ])

        bow_mass_after = (
            token_info[next_token_keys[0]]["bow_mass_at_this_step"]
            if len(next_token_keys) > 0 else np.nan
        )

        if (
            not np.isfinite(bow_mass_before) or
            not np.isfinite(bow_mass_after) or
            bow_mass_before <= 0 or
            bow_mass_after <= 0
        ):
            fixed_surprisal = np.nan
        else:
            fixed_surprisal = vanilla_surprisal - np.log(bow_mass_before) + np.log(bow_mass_after)

        rows.append({
            "IA_ID": word_idx,
            "word_from_text": word,
            vanilla_col: vanilla_surprisal,
            fixed_col: fixed_surprisal,
            "bow_mass_before": bow_mass_before,
            "bow_mass_after": bow_mass_after,
        })

    return pd.DataFrame(rows)

@torch.no_grad()
def compute_word_lm_signals_chunked(
    paragraph_text,
    tokenizer,
    model,
    device,
    stride=32,
    attention_layer_idx=-1,
    hidden_layer_idx=-1,
    feature_prefix=None,
):
    max_len = tokenizer.model_max_length
    if max_len is None or max_len > 100000:
        max_len = 128

    enc = tokenizer(
        paragraph_text,
        return_tensors=None,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_len,
        stride=stride,
        add_special_tokens=True,
    )

    word_spans = get_word_spans(paragraph_text)
    token_info = {}
    n_windows = len(enc["input_ids"])

    if feature_prefix is None:
        top1_col = "lm_top1_confidence"
        ent_col = "lm_attention_entropy"
        dist_col = "lm_attention_distance"
        hidden_col = "lm_hidden_norm"
        change_col = "lm_layer_change_norm"
    else:
        top1_col = f"{feature_prefix}_top1_confidence"
        ent_col = f"{feature_prefix}_attention_entropy"
        dist_col = f"{feature_prefix}_attention_distance"
        hidden_col = f"{feature_prefix}_hidden_norm"
        change_col = f"{feature_prefix}_layer_change_norm"

    for w in range(n_windows):
        input_ids = torch.tensor([enc["input_ids"][w]], device=device)
        attention_mask = torch.tensor([enc["attention_mask"][w]], device=device)
        offsets = enc["offset_mapping"][w]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            output_hidden_states=True,
        )

        logits = outputs.logits
        attentions = outputs.attentions
        hidden_states = outputs.hidden_states

        if attentions is None:
            raise ValueError("attentions=None; eager attention is required")

        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1).squeeze(0)
        probs = torch.exp(log_probs)
        top1_conf = probs.max(dim=-1).values

        attn_layer = attentions[attention_layer_idx].squeeze(0)
        mean_attn = attn_layer.mean(dim=0)

        h_curr = hidden_states[hidden_layer_idx].squeeze(0)
        h_prev = hidden_states[hidden_layer_idx - 1].squeeze(0)

        pred_offsets = offsets[1:]

        for i, (tok_start, tok_end) in enumerate(pred_offsets):
            if tok_start == tok_end == 0:
                continue

            key = (tok_start, tok_end)
            pos = i + 1

            if key in token_info:
                continue

            attn_vec = mean_attn[pos, :pos + 1]
            attn_vec = attn_vec / attn_vec.sum().clamp_min(1e-12)

            attn_entropy = -(attn_vec * torch.log(attn_vec.clamp_min(1e-12))).sum().item()

            indices = torch.arange(pos + 1, device=attn_vec.device)
            backward_dist = (pos - indices).float()
            attn_distance = (attn_vec * backward_dist).sum().item()

            hidden_norm = torch.norm(h_curr[pos], p=2).item()
            layer_change_norm = torch.norm(h_curr[pos] - h_prev[pos], p=2).item()

            token_info[key] = {
                top1_col: float(top1_conf[i].item()),
                ent_col: float(attn_entropy),
                dist_col: float(attn_distance),
                hidden_col: float(hidden_norm),
                change_col: float(layer_change_norm),
            }

    rows = []
    for word_idx, (word, w_start, w_end) in enumerate(word_spans, start=1):
        word_token_keys = sorted([
            key for key in token_info.keys()
            if (key[0] < w_end) and (key[1] > w_start)
        ])

        if len(word_token_keys) == 0:
            rows.append({
                "IA_ID": word_idx,
                "word_from_text": word,
                top1_col: np.nan,
                ent_col: np.nan,
                dist_col: np.nan,
                hidden_col: np.nan,
                change_col: np.nan,
            })
            continue

        rows.append({
            "IA_ID": word_idx,
            "word_from_text": word,
            top1_col: np.mean([token_info[k][top1_col] for k in word_token_keys]),
            ent_col: np.mean([token_info[k][ent_col] for k in word_token_keys]),
            dist_col: np.mean([token_info[k][dist_col] for k in word_token_keys]),
            hidden_col: np.mean([token_info[k][hidden_col] for k in word_token_keys]),
            change_col: np.mean([token_info[k][change_col] for k in word_token_keys]),
        })

    return pd.DataFrame(rows)