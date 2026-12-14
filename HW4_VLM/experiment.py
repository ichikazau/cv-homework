"""Обучение и оценка SmolVLM в ДЗ 4. Запуск из ноутбука или командной строки."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from decimal import Decimal
import gc
import json
import os
from pathlib import Path
import random
import re
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from data import load_image, prepare_data, prepare_video_data, read_frames, select_split, video_info


SEED = 17
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
MODES = ("connector", "connector_lora")
CONDITIONS = ("original", "128px", "center", "gray", "swap")
VIDEO_CONDITIONS = ("single", "forward", "reverse", "repeat")
TYPES = {0: "human", 1: "machine"}
PROMPT = "Answer with only the result, without explanation. Question: "


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fit_long_side(image, side, enlarge=False):
    width, height = image.size
    scale = side / max(width, height)
    if scale == 1 or scale > 1 and not enlarge:
        return image
    return image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS
    )


def normalize(text):
    return " ".join(str(text).casefold().split())


def numeric(text):
    text = normalize(text).replace("−", "-").replace("–", "-").strip()
    match = re.fullmatch(
        r"([+-]?(?:[0-9]{1,3}(?:[, ][0-9]{3})+|[0-9]+|(?=\.))(?:\.[0-9]+)?)(?:\s*(%|percent))?",
        text,
    )
    if not match:
        return None
    value, unit = match.groups()
    result = Decimal(value.replace(",", "").replace(" ", ""))
    return result / 100 if unit else result


def score(prediction, references):
    normalized = normalize(prediction)
    exact = any(normalized == normalize(reference) for reference in references)
    if exact:
        return True, True
    predicted = numeric(prediction)
    if predicted is None:
        return False, False
    for reference in references:
        target = numeric(reference)
        if target is not None and abs(predicted - target) <= abs(target) * Decimal("0.05"):
            return False, True
    return False, False


def metrics(rows):
    result = {}
    for group in ("all", "human", "machine"):
        current = [row for row in rows if group == "all" or TYPES[row["question_type"]] == group]
        if current:
            flags = [score(row["prediction"], row["answers"]) for row in current]
            result[group] = {
                "n": len(current),
                "exact": sum(exact for exact, _ in flags) / len(current),
                "relaxed": sum(relaxed for _, relaxed in flags) / len(current),
            }
    return result


def chart_variants(records):
    """Назначить одну и ту же валидную подмену обоим состояниям модели."""
    swaps = {}
    for index, row in enumerate(records):
        other = next(
            records[(index + shift) % len(records)]
            for shift in range(1, len(records))
            if records[(index + shift) % len(records)]["group"] != row["group"]
        )
        assert other["split"] == row["split"]
        swaps[row["id"]] = other
    return swaps


def chart_image(root, record, condition, swaps):
    if condition == "swap":
        return fit_long_side(load_image(root, swaps[record["id"]]), 512)
    image = load_image(root, record)
    width, height = image.size
    if condition == "128px":
        image = fit_long_side(image, 128, enlarge=True)
    elif condition == "center":
        box = (round(width * 0.2), round(height * 0.2), round(width * 0.8), round(height * 0.8))
        image = image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
    elif condition == "gray":
        image = Image.new("RGB", image.size, (127, 127, 127))
    return fit_long_side(image, 512)


def shuffled_order(records):
    return random.Random(SEED).sample(records, len(records))


def validation_subset(records, limit):
    if limit >= len(records):
        return records
    return sorted(
        [row for row in records if row["question_type"] == 0][:limit // 2]
        + [row for row in records if row["question_type"] == 1][:limit // 2],
        key=lambda row: row["id"],
    )


class Experiment:
    def __init__(self, data_root, model_path=None, batch_size=8):
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.model_path = model_path or os.getenv("HW4_MODEL_PATH", MODEL_ID)
        self.revision_arg = {"revision": REVISION} if self.model_path == MODEL_ID else {}
        self.processor = AutoProcessor.from_pretrained(self.model_path, **self.revision_arg)
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": 512}
        self.processor.tokenizer.padding_side = "left"
        self.features = {}
        self.encodings = {}

    def new_model(self, mode="base"):
        torch.manual_seed(SEED)
        model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, dtype=self.dtype, attn_implementation="sdpa", **self.revision_arg
        )
        model.requires_grad_(False)
        if mode == "connector_lora":
            adapter = LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                target_modules=r"model\.text_model\.layers\.\d+\.self_attn\.[qv]_proj",
            )
            model = inject_adapter_in_model(adapter, model)
        if mode in MODES:
            model.model.connector.requires_grad_(True)
            model.model.connector.float()
            for name, parameter in model.named_parameters():
                if "lora_" in name:
                    parameter.data = parameter.data.float()
        self.parameter_counts(model, mode)
        return model.to(self.device).eval()

    def parameter_counts(self, model, mode):
        counts = {"connector": 0, "lora": 0, "frozen": 0}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                counts["frozen"] += parameter.numel()
            elif name.startswith("model.connector."):
                counts["connector"] += parameter.numel()
            elif ".text_model." in name and re.search(r"\.[qv]_proj\.lora_[AB]\.", name):
                counts["lora"] += parameter.numel()
            else:
                raise AssertionError(f"Неожиданный обучаемый параметр: {name}")
        assert bool(counts["connector"]) == (mode in MODES)
        assert bool(counts["lora"]) == (mode == "connector_lora")
        return counts

    def autocast(self):
        if self.dtype == torch.bfloat16:
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    def render_prompt(self, question, number_images=1, answer=None):
        text = [{"type": "image"} for _ in range(number_images)]
        text.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": text}]
        if answer is not None:
            messages.append({"role": "assistant", "content": str(answer)})
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=answer is None
        )

    def encode(self, items, answers=None):
        prompts = [
            self.render_prompt(question, len(images), None if answers is None else answers[index])
            for index, (question, images) in enumerate(items)
        ]
        return self.processor(
            text=prompts, images=[images for _, images in items], return_tensors="pt",
            padding=True, add_special_tokens=False,
        )

    def text_encodings(self, prompts):
        """Подстановка, которую Idefics3Processor использует без разбиения изображения."""
        token = self.processor.image_token
        image_prompt = (
            self.processor.fake_image_token + self.processor.global_image_tag
            + token * self.processor.image_seq_len + self.processor.fake_image_token
        )
        expanded = [prompt.replace(token, image_prompt) for prompt in prompts]
        return self.processor.tokenizer(
            expanded, add_special_tokens=False, padding=True, return_tensors="pt"
        )

    def train_encoding(self, row, answer_logits=False):
        if row["id"] not in self.encodings:
            question = PROMPT + row["question"]
            full = self.text_encodings([self.render_prompt(question, answer=row["answers"][0])])
            prefix = self.text_encodings([self.render_prompt(question)])["input_ids"]
            token_ids = full["input_ids"]
            length = prefix.shape[-1]
            if not torch.equal(token_ids[:, :length], prefix):
                raise ValueError(f"Граница токенов не совпала с шаблоном для {row['id']}")
            labels = token_ids.clone()
            labels[:, :length] = -100
            labels[~full["attention_mask"].bool()] = -100
            assert (labels != -100).any()
            encoding = {
                "input_ids": token_ids, "attention_mask": full["attention_mask"], "labels": labels,
            }
            self.encodings[row["id"]] = encoding, token_ids.shape[1] - length + 1
        encoding, span = self.encodings[row["id"]]
        batch = {key: value.to(self.device) for key, value in encoding.items()}
        if answer_logits:
            # Сохраняем последний токен префикса для предсказания первого токена ответа.
            batch["labels"] = batch["labels"][:, -span:].contiguous()
            batch["logits_to_keep"] = span
        return batch

    @torch.no_grad()
    def vision(self, model, batch):
        pixels = batch["pixel_values"].flatten(0, 1).to(self.device, self.dtype)
        masks = batch["pixel_attention_mask"].flatten(0, 1).to(self.device)
        real = masks.flatten(1).any(1)
        pixels, masks = pixels[real], masks[real]
        patch = model.config.vision_config.patch_size
        masks = masks.unfold(1, patch, patch).unfold(2, patch, patch).any(-1).any(-1)
        with self.autocast():
            return model.model.vision_model(pixel_values=pixels, patch_attention_mask=masks).last_hidden_state

    def precompute(self, model, records, condition="original", swaps=None):
        swaps = swaps or {}
        def feature_key(row):
            if condition == "gray":
                return ("gray", "uniform")
            if condition == "swap":
                return ("original", swaps[row["id"]]["group"])
            return (condition, row["group"])

        pending = {}
        for row in records:
            key = feature_key(row)
            if key not in self.features:
                pending.setdefault(key, row)
        keys = list(pending)
        for start in range(0, len(keys), self.batch_size):
            chunk = keys[start:start + self.batch_size]
            items = [
                (PROMPT + pending[key]["question"], [chart_image(self.data_root, pending[key], condition, swaps)])
                for key in chunk
            ]
            features = self.vision(model, self.encode(items)).cpu()
            for key, feature in zip(chunk, features, strict=True):
                self.features[key] = feature
        return [self.features[feature_key(row)] for row in records]

    @torch.no_grad()
    def generate(self, model, items, vision_features=None):
        model.eval()
        if vision_features is None:
            batch = self.encode(items)
            vision_features = self.vision(model, batch)
        else:
            batch = self.text_encodings([self.render_prompt(question, len(images)) for question, images in items])
        data = {key: batch[key].to(self.device) for key in ("input_ids", "attention_mask")}
        assert int(data["input_ids"].eq(model.config.image_token_id).sum()) == (
            vision_features.shape[0] * self.processor.image_seq_len
        )
        with self.autocast():
            projected = model.model.connector(vision_features.to(self.device))
            output = model.generate(
                **data, image_hidden_states=projected, do_sample=False,
                max_new_tokens=32, use_cache=True, bad_words_ids=[[model.config.image_token_id]],
            )
        tokens = output[:, data["input_ids"].shape[1]:]
        return [text.strip() for text in self.processor.batch_decode(tokens, skip_special_tokens=True)]

    @torch.no_grad()
    def score_video_answers(self, model, question, vision_features, candidates):
        """Оценить продолжения ответа, раздельно учитывая последний токен реплики."""
        model.eval()
        prefix = self.render_prompt(question, len(vision_features))
        end_of_utterance = self.processor.end_of_utterance_token
        batch = self.text_encodings([f"{prefix} {answer}{end_of_utterance}" for answer in candidates])
        prefix_ids = self.text_encodings([prefix])["input_ids"][0]
        lengths = batch["attention_mask"].sum(1) - len(prefix_ids)
        end_id = self.processor.tokenizer.convert_tokens_to_ids(end_of_utterance)
        for token_ids, mask, length in zip(batch["input_ids"], batch["attention_mask"], lengths, strict=True):
            attended = token_ids[mask.bool()]
            if length < 2 or attended[-1] != end_id or not torch.equal(attended[:len(prefix_ids)], prefix_ids):
                raise ValueError("Кандидат должен продолжать префикс и заканчиваться токеном конца реплики")
        ids = batch["input_ids"].to(self.device)
        attention = batch["attention_mask"].to(self.device)
        positions = attention.cumsum(1).sub(1).clamp_min(0)
        steps = int(lengths.max())
        with self.autocast():
            projected = model.model.connector(vision_features.to(self.device))
            # В каждом элементе пакета те же изображения; меняется только ответ.
            prediction = model(
                input_ids=ids, attention_mask=attention, position_ids=positions,
                image_hidden_states=projected.repeat(len(candidates), 1, 1),
                logits_to_keep=steps + 1, use_cache=False,
            )
        logits = prediction.logits[:, :-1].float()
        targets = ids[:, -steps:]
        token_scores = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        steps_mask = torch.arange(-steps, 0, device=self.device) >= -lengths[:, None].to(self.device)
        content_scores = token_scores[:, :-1].masked_fill(~steps_mask[:, :-1], 0).sum(1)
        return (
            content_scores.cpu().numpy(),
            token_scores[:, -1].cpu().numpy(),
            lengths.numpy(),
        )

    def score_video_classes(self, model, question, vision_features, number_classes):
        """Оценить полные числовые реплики до конца хода ассистента."""
        candidates = [str(index) for index in range(1, number_classes + 1)]
        content, end, lengths = self.score_video_answers(model, question, vision_features, candidates)
        scores = content + end
        return (
            candidates[int(scores.argmax())],
            dict(zip(candidates, scores.tolist(), strict=True)),
            dict(zip(candidates, lengths.tolist(), strict=True)),
        )

    def predict_chart(self, model, rows, condition="original", swaps=None):
        features = self.precompute(model, rows, condition, swaps)
        results = []
        for start in range(0, len(rows), self.batch_size):
            portion = rows[start:start + self.batch_size]
            placeholders = [(PROMPT + row["question"], [None]) for row in portion]
            predicted = self.generate(model, placeholders, torch.stack(features[start:start + len(portion)]))
            results.extend(dict(row, prediction=prediction) for row, prediction in zip(portion, predicted, strict=True))
        return results

    def gradients(self, model):
        groups = defaultdict(list)
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                group = "lora" if "lora_" in name else "connector"
                groups[group].append(parameter.grad.detach().norm() ** 2)
        return {group: torch.stack(values).sum().sqrt().item() for group, values in groups.items()}

    def save_delta(self, model, path):
        tensors = {
            name: parameter.detach().float().cpu().contiguous()
            for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        save_file(tensors, str(temporary), metadata={"base_model": MODEL_ID, "revision": REVISION})
        temporary.replace(path)

    def load_delta(self, mode, path):
        model = self.new_model(mode)
        expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        tensors = load_file(str(path))
        if tensors.keys() != expected:
            raise ValueError(f"Состав чекпойнта {path} не совпал с режимом {mode}")
        model.load_state_dict(tensors, strict=False)
        return model

    def inspect(self, train):
        model = self.new_model("connector")
        samples = []
        phase_shapes = {}
        handles = [
            model.model.vision_model.register_forward_hook(
                lambda _, args, result: phase_shapes.__setitem__("vision_out", list(result.last_hidden_state.shape))
            ),
            model.model.connector.register_forward_hook(
                lambda _, args, result: phase_shapes.__setitem__("connector_out", list(result.shape))
            ),
            model.model.text_model.register_forward_pre_hook(
                lambda _, args, kwargs: phase_shapes.__setitem__("language_in", list(kwargs["inputs_embeds"].shape)),
                with_kwargs=True,
            ),
        ]
        for index, row in enumerate(train[:3]):
            image = load_image(self.data_root, row)
            bounded = fit_long_side(image, 512)
            batch = self.encode([(PROMPT + row["question"], [bounded])], [row["answers"][0]])
            example = self.train_encoding(row)
            assert torch.equal(batch["input_ids"], example["input_ids"].cpu())
            visual = int(batch["input_ids"].eq(model.config.image_token_id).sum())
            samples.append({
                "id": row["id"], "input_size": list(image.size), "bounded_size": list(bounded.size),
                "pixel_values": list(batch["pixel_values"].shape), "visual_tokens": visual,
                "nonvisual_tokens": int(batch["attention_mask"].sum()) - visual,
                "target_tokens": int(example["labels"].ne(-100).sum()),
            })
            if index == 0:
                vision = self.vision(model, batch)
                with self.autocast():
                    projected = model.model.connector(vision)
                    output = model(**example, image_hidden_states=projected, use_cache=False)
                output.loss.backward()
                phase_shapes["language_logits"] = list(output.logits.shape)
                phase_shapes["vision_requires_grad"] = vision.requires_grad
                phase_shapes["connector_requires_grad"] = projected.requires_grad
                phase_shapes["gradient_norms"] = self.gradients(model)
                phase_shapes["language_parameter_gradients"] = sum(
                    p.grad is not None for p in model.model.text_model.parameters()
                )
                tokenizer = self.processor.tokenizer
                token_rows = [
                    {"position": position, "token": tokenizer.convert_ids_to_tokens(token),
                     "label": label, "target": label != -100}
                    for position, (token, label) in enumerate(zip(
                        example["input_ids"][0].tolist(), example["labels"][0].tolist(), strict=True
                    ))
                ]
        for handle in handles:
            handle.remove()
        return {"samples": samples, "phase_shapes": phase_shapes, "tokens": token_rows}

    def fit_mode(self, mode, train, validation, artifact_root, learning_rates, updates, accumulation):
        trial_log, best_key, best_trial = [], (-1, -1, -1, -1), None
        order = shuffled_order(train)[:updates * accumulation]
        if len(order) != updates * accumulation:
            raise ValueError("Число микропакетов превышает число обучающих вопросов")
        delta_path = Path(artifact_root) / "weights" / f"{mode}.safetensors"
        checkpoint_steps = sorted({max(1, updates // 2), updates})
        for learning_rate in learning_rates:
            model = self.new_model(mode)
            counts = self.parameter_counts(model, mode)
            vision = self.precompute(model, order)
            parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
            log = {"lr": learning_rate, "updates": [], "validation": []}
            for step in range(1, updates + 1):
                model.train()
                model.model.vision_model.eval()
                optimizer.zero_grad(set_to_none=True)
                loss_total = 0.0
                for offset in range(accumulation):
                    index = (step - 1) * accumulation + offset
                    batch = self.train_encoding(order[index], answer_logits=True)
                    with self.autocast():
                        projected = model.model.connector(vision[index].unsqueeze(0).to(self.device))
                        output = model(**batch, image_hidden_states=projected, use_cache=False)
                        loss = output.loss
                    (loss / accumulation).backward()
                    loss_total += loss.detach().item() / accumulation
                norms = self.gradients(model)
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                log["updates"].append({"step": step, "loss": loss_total, "gradient_norms": norms})
                if step in checkpoint_steps:
                    predictions = self.predict_chart(model, validation)
                    measured = metrics(predictions)
                    print(mode, f"lr={learning_rate:g}", f"step={step}", measured["all"], flush=True)
                    log["validation"].append({"step": step, "metrics": measured})
                    key = (measured["all"]["relaxed"], measured["all"]["exact"], -step, -learning_rate)
                    if key > best_key:
                        best_key = key
                        best_trial = {"lr": learning_rate, "step": step, "metrics": measured}
                        self.save_delta(model, delta_path)
            trial_log.append(log)
            del parameters, optimizer, model
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        result = {
            "base_model": MODEL_ID, "base_revision": REVISION, "mode": mode,
            "trainable_parameter_groups": counts, "trials": trial_log, "chosen": best_trial,
            "weights": f"weights/{mode}.safetensors", "gradient_accumulation": accumulation,
            "train_ids": [row["id"] for row in order],
            "selection_ids": [row["id"] for row in validation],
        }
        write_json(Path(artifact_root) / f"logs_{mode}.json", result)
        return result


def class_prompt(classes):
    readable = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label) for label in classes]
    options = " | ".join(f"{index}: {label}" for index, label in enumerate(readable, 1))
    return f"What action is shown in the image sequence? Answer with the class number only. {options}"


def video_inputs(root, video_records):
    for row in video_records:
        info = video_info(root, row)
        indices = np.rint(np.linspace(0, info["frames"] - 1, 4)).astype(int).tolist()
        frames = [fit_long_side(frame, 512) for frame in read_frames(root, row, indices)]
        anchor = frames[2]
        yield row, indices, frames, {
            "single": [anchor], "forward": frames, "reverse": frames[::-1], "repeat": [anchor] * 4,
        }


def parse_class(answer, number_classes):
    text = normalize(answer)
    if not re.fullmatch(r"[0-9]{1,3}", text):
        return None
    value = int(text)
    return value if 1 <= value <= number_classes else None


def evaluate_video(experiment, model, video_root, video_data, decoding="class-number"):
    classes = video_data["classes"]
    rows = select_split(video_data["records"], "val", 12)
    question = class_prompt(classes)
    results = []
    for row, indices, frames, inputs in video_inputs(video_root, rows):
        batch = experiment.encode([(question, frames)])
        features = experiment.vision(model, batch)
        image_features = {
            "single": features[2:3], "forward": features,
            "reverse": features.flip(0), "repeat": features[2:3].repeat(4, 1, 1),
        }
        candidate_scores = {}
        candidate_lengths = None
        if decoding == "class-number":
            raw_predictions = {}
            for condition in VIDEO_CONDITIONS:
                answer, scores, lengths = experiment.score_video_classes(
                    model, question, image_features[condition], len(classes)
                )
                raw_predictions[condition] = answer
                candidate_scores[condition] = scores
                candidate_lengths = lengths
        else:
            raw_predictions = dict(zip(
                VIDEO_CONDITIONS, experiment.generate(
                    model, [(question, inputs[condition]) for condition in VIDEO_CONDITIONS],
                    torch.cat([image_features[condition] for condition in VIDEO_CONDITIONS]),
                ), strict=True
            ))
        results.append({
            "id": row["id"], "frame_indices": indices, "class_number": row["label"] + 1,
            "class_name": classes[row["label"]], "raw": raw_predictions,
            "parsed": {condition: parse_class(answer, len(classes)) for condition, answer in raw_predictions.items()},
            **({"candidate_log_probabilities": candidate_scores} if candidate_scores else {}),
        })
    summary = {
        condition: {
            "n": len(results),
            "accuracy": sum(row["parsed"][condition] == row["class_number"] for row in results) / len(results),
            "out_of_list": sum(row["parsed"][condition] is None for row in results),
        }
        for condition in VIDEO_CONDITIONS
    }
    result = {"metrics": summary, "rows": results, "classes": classes, "question": question, "decoding": decoding}
    if decoding == "class-number":
        result["candidate_token_counts"] = candidate_lengths
    return result


def run_chart(experiment, artifact_root, data, learning_rates, updates, accumulation, validation_limit):
    train, val, test = (select_split(data["records"], split) for split in ("train", "val", "test"))
    groups = [set(row["group"] for row in part) for part in (train, val, test)]
    assert not any(groups[i] & groups[j] for i, j in [(0, 1), (0, 2), (1, 2)])
    splits = {
        split: dict(Counter(TYPES[row["question_type"]] for row in rows))
        for split, rows in (("train", train), ("val", val), ("test", test))
    }
    print("ChartQA:", splits, flush=True)
    config = {
        "seed": SEED, "base_model": MODEL_ID, "base_revision": REVISION, "device": str(experiment.device),
        "gpu": torch.cuda.get_device_name() if experiment.device.type == "cuda" else None,
        "dtype": str(experiment.dtype), "data": data["source"], "splits": splits, "image_splitting": False,
        "longest_side": 512, "max_new_tokens": 32, "do_sample": False, "micro_batch": 1,
        "updates_per_trial": updates, "learning_rates": list(learning_rates),
        "gradient_accumulation": accumulation, "validation_for_selection": validation_limit,
        "inference_batch": experiment.batch_size,
        "lora": {"r": 8, "alpha": 16, "projections": ["q_proj", "v_proj"]},
        "question_template": PROMPT,
    }
    write_json(artifact_root / "configuration.json", config)
    result_path = artifact_root / "chart_results.json"
    inspected = experiment.inspect(train)
    write_json(artifact_root / "input_inspection.json", inspected)
    print("Формы:", inspected["phase_shapes"], flush=True)
    validation = validation_subset(val, validation_limit)
    for mode in MODES:
        experiment.fit_mode(mode, train, validation, artifact_root, learning_rates, updates, accumulation)
    swaps = chart_variants(test)
    result = {"validation": {}, "test": {}, "predictions": {}, "robustness": {}}
    for mode in ("base", *MODES):
        model = (
            experiment.new_model(mode) if mode == "base"
            else experiment.load_delta(mode, artifact_root / "weights" / f"{mode}.safetensors")
        )
        result["validation"][mode] = metrics(experiment.predict_chart(model, val))
        original = experiment.predict_chart(model, test)
        result["test"][mode] = metrics(original)
        result["predictions"][mode] = {"original": original}
        print("Val/Test", mode, result["validation"][mode], result["test"][mode], flush=True)
        if mode in MODES:
            result["robustness"][mode] = {}
            for condition in CONDITIONS:
                current = original if condition == "original" else experiment.predict_chart(model, test, condition, swaps)
                result["predictions"][mode][condition] = current
                result["robustness"][mode][condition] = {
                    "n": len(current),
                    "relaxed": metrics(current)["all"]["relaxed"],
                    "matches_original": sum(
                        normalize(a["prediction"]) == normalize(b["prediction"])
                        for a, b in zip(original, current, strict=True)
                    ) / len(current),
                }
                print("Test", mode, condition, result["robustness"][mode][condition], flush=True)
        result["swaps"] = {row_id: row["id"] for row_id, row in swaps.items()}
        write_json(result_path, result)
        del model
        gc.collect()
        if experiment.device.type == "cuda":
            torch.cuda.empty_cache()
    return result


def adapted_examples(result):
    rows = result["predictions"]["base"]["original"]
    conn = result["predictions"]["connector"]["original"]
    lora = result["predictions"]["connector_lora"]["original"]
    statuses = [(a, b, c) for a, b, c in zip(rows, conn, lora, strict=True)]
    cases = [
        ("LoRA исправляет исходный ответ", lambda flags: not flags[0] and flags[2]),
        ("Соединительный модуль исправляет исходный ответ", lambda flags: not flags[0] and flags[1]),
        ("LoRA теряет исходно верный ответ", lambda flags: flags[0] and not flags[2]),
        ("Ответ засчитан во всех состояниях по relaxed accuracy", lambda flags: all(flags)),
        ("Ошибка сохраняется во всех состояниях", lambda flags: not any(flags)),
    ]
    chosen = set()
    records = []
    for name, check in cases:
        item = next(
            (trio for trio in statuses if trio[0]["id"] not in chosen
             and check([score(row["prediction"], row["answers"])[1] for row in trio])), None
        )
        if item is not None:
            chosen.add(item[0]["id"])
            records.append((name, *item))
    for trio in statuses:
        if len(records) >= len(cases):
            break
        if trio[0]["id"] not in chosen:
            chosen.add(trio[0]["id"])
            records.append(("Дополнительный тестовый вопрос", *trio))
    return records


def robustness_examples(result):
    data = result["predictions"]["connector_lora"]
    chosen = set()
    examples = []
    cases = [
        ("Мелкая подпись", "128px",
         r"\b(?:legend|axis|label|title)\b|name of (?:the )?country|does .* (?:bar|portion) (?:represent|indicate)"),
        ("Поиск значения", "center", r"\bwhat\b.*\bvalue\b|\bhow many\b"),
        ("Сравнение величин", "center", r"greater|less|higher|lower|largest|smallest"),
        ("Числовое вычисление", "128px",
         r"sum of|average of|difference between|product of|multiply|divided by|ratio of (?:the )?(?:lowest|highest)"),
        ("Ответ без информативного изображения", "gray", r"."),
        ("Изменение после подмены", "swap", r"."),
    ]
    for name, condition, pattern in cases:
        candidates = [
            (row, modified) for row, modified in zip(data["original"], data[condition], strict=True)
            if row["id"] not in chosen and re.search(pattern, row["question"], flags=re.IGNORECASE)
        ]
        if not candidates:
            continue
        def priority(pair):
            original, modified = pair
            first = score(original["prediction"], original["answers"])[1]
            second = score(modified["prediction"], original["answers"])[1]
            changed = normalize(original["prediction"]) != normalize(modified["prediction"])
            return (second, not changed) if condition == "gray" else (first and not second, changed)
        row, modified = max(candidates, key=priority)
        chosen.add(row["id"])
        examples.append((name, condition, row, modified))
    return examples


def print_chart_results(result):
    for split in ("validation", "test"):
        print(f"\n{split:13} {'Состояние':18} {'Тип':10} {'N':>4} {'Exact':>8} {'Relaxed':>8}")
        for mode, summary in result[split].items():
            for group, value in summary.items():
                print(f"{'':13} {mode:18} {group:10} {value['n']:4} {value['exact']:8.1%} {value['relaxed']:8.1%}")
    print("\nПять тестовых вопросов:")
    for name, base, connector, lora in adapted_examples(result):
        print(f"\n{name}\n{base['question']}\nЭталон {base['answers']}")
        for mode, row in (("base", base), ("connector", connector), ("connector_lora", lora)):
            exact, relaxed = score(row["prediction"], row["answers"])
            verdict = "точно" if exact else "допуск 5%" if relaxed else "ошибка"
            print(f"   {mode:14} {row['prediction']!r} · {verdict}")


def plot_learning(logs):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for mode, log in logs.items():
        for trial in log["trials"]:
            trajectory = trial["updates"]
            axes[0].plot(
                [entry["step"] for entry in trajectory], [entry["loss"] for entry in trajectory],
                alpha=0.72, label=f"{mode}, LR={trial['lr']:g}",
            )
            measured = trial["validation"]
            axes[1].plot(
                [entry["step"] for entry in measured],
                [entry["metrics"]["all"]["relaxed"] for entry in measured], "o-",
                label=f"{mode}, LR={trial['lr']:g}",
            )
    axes[0].set(xlabel="Обновление", ylabel="Потеря на токенах ответа")
    axes[1].set(xlabel="Обновление", ylabel="Relaxed accuracy на выборке val")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    return figure


def plot_robustness(result):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    x = np.arange(len(CONDITIONS))
    titles = ("Исходное", "128 px", "Центр", "Серое", "Подмена")
    for index, mode in enumerate(MODES):
        summary = result["robustness"][mode]
        for axis, metric in zip(axes, ("relaxed", "matches_original"), strict=True):
            axis.bar(x + (index - 0.5) * 0.36, [summary[condition][metric] for condition in CONDITIONS],
                     width=0.36, label=mode)
            axis.set_xticks(x, titles)
            axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Relaxed accuracy")
    axes[1].set_ylabel("Доля совпадений с исходным ответом")
    axes[1].legend()
    return figure


def show_robustness_examples(root, test, result):
    swaps = chart_variants(test)
    examples = robustness_examples(result)
    figure, axes = plt.subplots(len(examples), 2, figsize=(12, 3.8 * len(examples)), squeeze=False)
    for pair, (name, condition, original, modified) in zip(axes, examples, strict=True):
        print(f"\n{name} [{original['id']}]\n{original['question']}\nЭталон {original['answers']}")
        for mode in MODES:
            predictions = result["predictions"][mode]
            before = next(row for row in predictions["original"] if row["id"] == original["id"])
            after = next(row for row in predictions[condition] if row["id"] == modified["id"])
            was_right = score(before["prediction"], original["answers"])[1]
            is_right = score(after["prediction"], original["answers"])[1]
            status = ("верно" if was_right else "ошибка") + " → " + ("верно" if is_right else "ошибка")
            print(f"   {mode:14} {before['prediction']!r} → {after['prediction']!r} · {status}")
        for axis, style in zip(pair, ("original", condition), strict=True):
            axis.imshow(chart_image(root, original, style, swaps))
            axis.set_title(style)
            axis.axis("off")
        pair[0].set_title(name + "\n" + textwrap.fill(original["question"], 58), fontsize=10)
    figure.tight_layout()
    return figure


def video_examples(result):
    conditions = (
        lambda row: row["class_number"] in row["parsed"].values(),
        lambda row: normalize(row["raw"]["forward"]) != normalize(row["raw"]["repeat"]),
        lambda row: normalize(row["raw"]["forward"]) != normalize(row["raw"]["reverse"]),
    )
    shown = []
    for condition in conditions:
        classes = {row["class_name"] for row in shown}
        example = next((row for row in result["rows"] if row["class_name"] not in classes and condition(row)), None)
        if example is not None:
            shown.append(example)
    for row in result["rows"]:
        if len(shown) >= 3:
            break
        if row["class_name"] not in {item["class_name"] for item in shown}:
            shown.append(row)
    return shown


def show_video_results(root, data, result, baseline=None, number_baseline=None):
    print(result["question"])
    label = "Правило, выбранное на калибровке" if number_baseline else "Выбор номера"
    for name, current in (
        (label, result), ("Прямой выбор номера", number_baseline), ("Свободная генерация", baseline),
    ):
        if current is None:
            continue
        print(f"\n{name}")
        for condition, value in current["metrics"].items():
            correct = round(value["accuracy"] * value["n"])
            print(f"{condition:8} {correct}/{value['n']} верно ({value['accuracy']:5.1%}), "
                  f"вне списка {value['out_of_list']}/{value['n']}")
    differences = [row for row in result["rows"] if normalize(row["raw"]["forward"]) != normalize(row["raw"]["repeat"])]
    print(f"\nРазные ответы для forward и repeat: {len(differences)}/{len(result['rows'])}")
    for row in differences:
        print(row["id"], row["class_name"], repr(row["raw"]["forward"]), repr(row["raw"]["repeat"]))
    shown = video_examples(result)
    rows = {row["id"]: row for row in data["records"]}
    figure, axes = plt.subplots(len(shown), 4, figsize=(13, 2.8 * len(shown)), squeeze=False)
    for axis_row, row in zip(axes, shown, strict=True):
        print(f"\n{row['id']} · {row['class_number']} {row['class_name']} · {row['raw']}")
        frames = read_frames(root, rows[row["id"]], row["frame_indices"])
        for axis, index, image in zip(axis_row, row["frame_indices"], frames, strict=True):
            axis.imshow(image)
            axis.set_title(f"Кадр {index}")
            axis.axis("off")
        axis_row[0].set_title(f"{row['class_name']}\nКадр {row['frame_indices'][0]}")
    figure.tight_layout()
    return figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prepare", "inspect", "chart", "video", "all"), default="all")
    parser.add_argument("--video-decoding", choices=("class-number", "free"), default="class-number")
    parser.add_argument("--data", type=Path, default=Path("data_hw4"))
    parser.add_argument("--video-data", type=Path, default=Path("data_hw4_video"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--model-path")
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--accumulation", type=int, default=20)
    parser.add_argument("--validation-limit", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=(0.0002, 0.0006))
    args = parser.parse_args()
    if args.updates < 1 or args.updates * len(args.learning_rates) > 100:
        parser.error("От 1 до 100 обновлений суммарно на режим")
    if not 2 <= args.validation_limit <= 160 or args.validation_limit % 2:
        parser.error("Нужно выбрать чётное число валидационных вопросов от 2 до 160")
    if args.stage == "prepare":
        data = prepare_data(args.data)
        print("ChartQA:", len(data["records"]), data["source"], flush=True)
        video = prepare_video_data(args.video_data)
        print("UCF101:", len(video["records"]), video["source"], flush=True)
        return
    if args.stage in ("inspect", "chart", "all"):
        data = prepare_data(args.data)
    if args.stage in ("video", "all"):
        video = prepare_video_data(args.video_data)
    experiment = Experiment(args.data, args.model_path, args.batch_size)
    if args.stage == "inspect":
        inspected = experiment.inspect(select_split(data["records"], "train"))
        write_json(args.artifacts / "input_inspection.json", inspected)
        print(inspected["phase_shapes"], flush=True)
    if args.stage in ("chart", "all"):
        run_chart(
            experiment, args.artifacts, data, args.learning_rates,
            args.updates, args.accumulation, args.validation_limit,
        )
    if args.stage in ("video", "all"):
        model = experiment.load_delta("connector_lora", args.artifacts / "weights" / "connector_lora.safetensors")
        measurements = evaluate_video(experiment, model, args.video_data, video, decoding=args.video_decoding)
        filename = "video_results_number.json" if args.video_decoding == "class-number" else "video_results_free.json"
        write_json(args.artifacts / filename, measurements)
        print(measurements["metrics"], flush=True)


if __name__ == "__main__":
    main()
