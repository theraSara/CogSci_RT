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

def _js_divergence_from_probs(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Jensen-Shannon divergence between two probability vectors.
    - Oh, B.-D. & Schuler, W. (2022).
      Entropy- and Distance-Based Predictors From GPT-2 Attention Patterns
      Predict Reading Times Over and Above GPT-2 Surprisal.
    """
    p = p / p.sum().clamp_min(eps)
    q = q / q.sum().clamp_min(eps)
    m = 0.5 * (p + q)

    kl_pm = (p * (torch.log(p.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum()
    kl_qm = (q * (torch.log(q.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum()

    return float((0.5 * (kl_pm + kl_qm)).item())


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
    max_len_override=None,
):
    max_len = max_len_override or tokenizer.model_max_length
    if max_len is None or max_len > 100000:
        max_len = 1024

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

    vanilla_col = f"{feature_prefix}_surprisal_vanilla"
    fixed_col = f"{feature_prefix}_surprisal_fixed"
    bow_before_col = f"{feature_prefix}_bow_mass_before"
    bow_after_col = f"{feature_prefix}_bow_mass_after"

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
                vanilla_col: np.nan,
                fixed_col: np.nan,
                bow_before_col: np.nan,
                bow_after_col: np.nan,
            })
            continue

        vanilla_surprisal = sum(
            token_info[key]["token_surprisal"]
            for key in word_token_keys
        )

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
            fixed_surprisal = (
                vanilla_surprisal
                - np.log(bow_mass_before)
                + np.log(bow_mass_after)
            )

        rows.append({
            "IA_ID": word_idx,
            "word_from_text": word,
            vanilla_col: vanilla_surprisal,
            fixed_col: fixed_surprisal,
            bow_before_col: bow_mass_before,
            bow_after_col: bow_mass_after,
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
    """
    Compute word-level LM-internal signals from a causal LM.
    - Attention entropy / distance:
      Oh & Schuler (2022), EMNLP.
    - Entropy reduction:
      Frank (2013); Lowder et al. (2018).
    - Prediction margin:
      simple competition-style confidence signal.
    - Surprisal-weighted representation update
    """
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
        er_col = "lm_entropy_reduction"
        shift_col = "lm_attention_shift_jsd"
        margin_col = "lm_prediction_margin"
        swru_col = "lm_surprisal_weighted_layer_change"
    else:
        top1_col = f"{feature_prefix}_top1_confidence"
        ent_col = f"{feature_prefix}_attention_entropy"
        dist_col = f"{feature_prefix}_attention_distance"
        hidden_col = f"{feature_prefix}_hidden_norm"
        change_col = f"{feature_prefix}_layer_change_norm"
        er_col = f"{feature_prefix}_entropy_reduction"
        shift_col = f"{feature_prefix}_attention_shift_jsd"
        margin_col = f"{feature_prefix}_prediction_margin"
        swru_col = f"{feature_prefix}_surprisal_weighted_layer_change"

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

        logits = outputs.logits                         # [1, seq, vocab]
        attentions = outputs.attentions             # tuple of [1, heads, seq, seq]
        hidden_states = outputs.hidden_states       # tuple of [1, seq, d]

        if attentions is None:
            raise ValueError("attentions=None; eager attention is required")

        # Distribution used to predict token at position t is logits[:, t-1, :]
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1).squeeze(0)   # [seq-1, vocab]
        probs = torch.exp(log_probs)

        top1_conf = probs.max(dim=-1).values
        entropy_before = -(probs * log_probs).sum(dim=-1)

        # Observed token surprisal at each prediction step
        target_ids = input_ids[:, 1:].squeeze(0)
        token_log_probs = log_probs.gather(
            dim=-1,
            index=target_ids.unsqueeze(-1)
        ).squeeze(-1)
        token_surprisal = -token_log_probs

        # Prediction margin = p1 - p2
        top2_probs = torch.topk(probs, k=2, dim=-1).values
        prediction_margin = top2_probs[:, 0] - top2_probs[:, 1]

        # Attention
        attn_layer = attentions[attention_layer_idx].squeeze(0)   # [heads, seq, seq]
        mean_attn = attn_layer.mean(dim=0)                        # [seq, seq]

        # Hidden states
        h_curr = hidden_states[hidden_layer_idx].squeeze(0)       # [seq, d]
        h_prev = hidden_states[hidden_layer_idx - 1].squeeze(0)   # [seq, d]

        pred_offsets = offsets[1:]  

        for i, (tok_start, tok_end) in enumerate(pred_offsets):
            if tok_start == tok_end == 0:
                continue

            key = (tok_start, tok_end)
            pos = i + 1  

            if key in token_info:
                continue


            attn_vec_full = mean_attn[pos, :pos + 1]
            attn_vec_full = attn_vec_full / attn_vec_full.sum().clamp_min(1e-12)

            attn_entropy = float(
                -(attn_vec_full * torch.log(attn_vec_full.clamp_min(1e-12))).sum().item()
            )

            indices = torch.arange(pos + 1, device=attn_vec_full.device)
            backward_dist = (pos - indices).float()
            attn_distance = float((attn_vec_full * backward_dist).sum().item())

            # Attention shift:
            # Compare:
            # - previous token's attention over context positions [0..pos-1)
            # - current token's attention over previous context positions [0..pos-1)
            if pos >= 2:
                prev_attn = mean_attn[pos - 1, :pos]  
                curr_prev_only = mean_attn[pos, :pos]    

                prev_attn = prev_attn / prev_attn.sum().clamp_min(1e-12)
                curr_prev_only = curr_prev_only / curr_prev_only.sum().clamp_min(1e-12)

                attn_shift_jsd = _js_divergence_from_probs(prev_attn, curr_prev_only)
            else:
                attn_shift_jsd = np.nan

            hidden_norm = float(torch.norm(h_curr[pos], p=2).item())
            layer_change_norm = float(torch.norm(h_curr[pos] - h_prev[pos], p=2).item())


            surprisal_weighted_layer_change = float(
                (token_surprisal[i] * layer_change_norm).item()
            )

            token_info[key] = {
                top1_col: float(top1_conf[i].item()),
                ent_col: attn_entropy,
                dist_col: attn_distance,
                hidden_col: hidden_norm,
                change_col: layer_change_norm,
                er_col: float(entropy_before[i].item()),   # entropy before token
                shift_col: attn_shift_jsd,
                margin_col: float(prediction_margin[i].item()),
                swru_col: surprisal_weighted_layer_change,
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
                er_col: np.nan,
                shift_col: np.nan,
                margin_col: np.nan,
                swru_col: np.nan,
            })
            continue

        first_key = word_token_keys[0]

        next_token_keys = sorted([
            key for key in token_info.keys()
            if key[0] >= w_end
        ])

        entropy_before_word = token_info[first_key][er_col]

        if len(next_token_keys) > 0:
            first_next_key = next_token_keys[0]
            entropy_after_word = token_info[first_next_key][er_col]
            entropy_reduction = entropy_before_word - entropy_after_word
        else:
            entropy_reduction = np.nan

        shift_vals = [token_info[k][shift_col] for k in word_token_keys]
        shift_vals = [v for v in shift_vals if np.isfinite(v)]
        shift_value = np.mean(shift_vals) if len(shift_vals) > 0 else np.nan

        rows.append({
            "IA_ID": word_idx,
            "word_from_text": word,
            top1_col: np.mean([token_info[k][top1_col] for k in word_token_keys]),
            ent_col: np.mean([token_info[k][ent_col] for k in word_token_keys]),
            dist_col: np.mean([token_info[k][dist_col] for k in word_token_keys]),
            hidden_col: np.mean([token_info[k][hidden_col] for k in word_token_keys]),
            change_col: np.mean([token_info[k][change_col] for k in word_token_keys]),
            er_col: entropy_reduction,
            shift_col: shift_value,
            margin_col: np.mean([token_info[k][margin_col] for k in word_token_keys]),
            swru_col: np.mean([token_info[k][swru_col] for k in word_token_keys]),
        })

    return pd.DataFrame(rows)