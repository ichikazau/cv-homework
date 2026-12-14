"""Выбор правила вывода SmolVLM для видео на отдельной части UCF101."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from data import digest, prepare_video_data, select_split
from experiment import (
    MODEL_ID, REVISION, SEED, VIDEO_CONDITIONS, Experiment, class_prompt, video_inputs, write_json,
)


ACTION_TEXT = {
    "ApplyEyeMakeup": ("applying eye makeup", "apply eye shadow or eyeliner around an eye"),
    "ApplyLipstick": ("applying lipstick", "apply lipstick to the lips"),
    "Archery": ("archery", "draw a bow and shoot an arrow"),
    "BabyCrawling": ("baby crawling", "a baby moves on hands and knees"),
    "BalanceBeam": ("balance beam gymnastics", "a gymnast performs on a narrow raised beam"),
    "BandMarching": ("marching band", "a band marches while playing musical instruments"),
    "BaseballPitch": ("baseball pitching", "a pitcher throws a baseball toward home plate"),
    "Basketball": ("playing basketball", "dribble or shoot a basketball from the court"),
    "BasketballDunk": ("basketball dunk", "jump and push a basketball down through the hoop"),
    "BenchPress": ("bench pressing", "lie on a bench and press a barbell upward"),
}


def video_prompts(classes):
    names, descriptions = zip(*(ACTION_TEXT[label] for label in classes), strict=True)
    numbers = tuple(str(index) for index in range(1, len(classes) + 1))
    action_question = "What action is shown in the image sequence? "
    specs = {"number": {"question": class_prompt(classes), "answers": numbers}}
    for method, legend, answers, instruction in (
        ("described-number", descriptions, numbers, "Answer with the class number only."),
        ("name", names, names, "Answer using the exact action name only."),
        ("description", descriptions, descriptions, "Answer using the exact action description only."),
    ):
        options = " | ".join(f"{index}: {label}" for index, label in zip(numbers, legend, strict=True))
        specs[method] = {"question": f"{action_question}{instruction} {options}", "answers": answers}
    return specs


def calibration_rows(video_data, target_rows, per_class):
    target_groups = {row["group"] for row in target_rows}
    training = select_split(video_data["records"], "train")
    chosen = []
    for label in range(len(video_data["classes"])):
        by_group = {}
        candidates = [
            row for row in training if row["label"] == label and row["group"] not in target_groups
        ]
        for row in candidates:
            by_group.setdefault(row["group"], row)
        groups = sorted(by_group, key=lambda group: digest([SEED, label, group]))
        if len(groups) < per_class:
            raise ValueError(f"Недостаточно независимых групп для класса {label + 1}")
        chosen.extend(by_group[group] for group in groups[:per_class])
    return sorted(chosen, key=lambda row: digest([SEED, row["id"]]))


def candidate_rules(prompts):
    return [
        {
            "prompt": prompt,
            "end_of_utterance": end,
            "normalize_by_length": normalize,
            "gray_weight": gray_weight,
        }
        for prompt in prompts
        for end in (True, False)
        for normalize in (False, True)
        for gray_weight in (0.0, 0.5, 1.0)
    ]


def summarize(rows):
    n = len(rows)
    result = {}
    for condition in VIDEO_CONDITIONS:
        correct = sum(row["parsed"][condition] == row["class_number"] for row in rows)
        result[condition] = {
            "n": n, "correct": correct, "accuracy": correct / n,
            "out_of_list": sum(row["parsed"][condition] is None for row in rows),
        }
    return result


class VideoEvidence:
    def __init__(self, experiment, model, prompts):
        self.experiment = experiment
        self.model = model
        self.prompts = prompts
        gray = Image.new("RGB", (512, 512), (127, 127, 127))
        tokenized = experiment.encode([(next(iter(prompts.values()))["question"], [gray])])
        hidden = experiment.vision(model, tokenized)
        self.gray_scores = {
            prompt: {
                length: self.score(prompt, hidden.repeat(length, 1, 1))
                for length in (1, 4)
            }
            for prompt in prompts
        }

    def score(self, prompt, vision):
        spec = self.prompts[prompt]
        return self.experiment.score_video_answers(
            self.model, spec["question"], vision, spec["answers"]
        )

    def score_rows(self, root, records):
        entries = []
        question = next(iter(self.prompts.values()))["question"]
        for index, (record, indices, frames, _) in enumerate(video_inputs(root, records), 1):
            features = self.experiment.vision(self.model, self.experiment.encode([(question, frames)]))
            variants = {
                "single": features[2:3], "forward": features,
                "reverse": features.flip(0), "repeat": features[2:3].repeat(4, 1, 1),
            }
            image_scores = {
                prompt: {condition: self.score(prompt, vision) for condition, vision in variants.items()}
                for prompt in self.prompts
            }
            entries.append((record, indices, image_scores))
            if index % 10 == 0 or index == len(records):
                print(f"UCF101: обработано {index}/{len(records)}", flush=True)
        return entries

    def predict(self, entries, rule, classes):
        prompt = rule["prompt"]
        rows = []
        for record, indices, image_scores in entries:
            parsed, scores_by_condition = {}, {}
            for condition in VIDEO_CONDITIONS:
                gray = self.gray_scores[prompt][1 if condition == "single" else 4]
                image = image_scores[prompt][condition]
                content, end, lengths = image
                if not np.array_equal(lengths, gray[2]):
                    raise ValueError("Кандидаты для кадров и серого входа должны иметь одинаковую токенизацию")
                use_end = int(rule["end_of_utterance"])
                scores = content + use_end * end
                scores = scores - rule["gray_weight"] * (gray[0] + use_end * gray[1])
                if rule["normalize_by_length"]:
                    scores = scores / (lengths - 1 + use_end)
                if not np.isfinite(scores).all():
                    raise ValueError("Итоговый балл одного из классов не является конечным числом")
                parsed[condition] = int(scores.argmax()) + 1
                scores_by_condition[condition] = {
                    str(index): float(value) for index, value in enumerate(scores, 1)
                }
            rows.append({
                "id": record["id"], "group": record["group"], "frame_indices": indices,
                "class_number": record["label"] + 1, "class_name": classes[record["label"]],
                "raw": {key: str(value) for key, value in parsed.items()}, "parsed": parsed,
                "candidate_scores": scores_by_condition,
            })
        return rows


def reciprocal_rank(rows):
    total = 0.0
    for row in rows:
        true_option = str(row["class_number"])
        for scores in row["candidate_scores"].values():
            ordered = sorted(scores, key=lambda key: (-scores[key], int(key)))
            total += 1 / (1 + ordered.index(true_option))
    return total / (len(rows) * len(VIDEO_CONDITIONS))


def run_video_calibration(experiment, model, root, video_data, artifact_root, per_class=4):
    classes = video_data["classes"]
    targets = select_split(video_data["records"], "val", 12)
    calibration = calibration_rows(video_data, targets, per_class)
    prompts = video_prompts(classes)
    evidence = VideoEvidence(experiment, model, prompts)
    scores = evidence.score_rows(root, calibration)
    comparison = []
    for rule in candidate_rules(prompts):
        predicted = evidence.predict(scores, rule, classes)
        condition_metrics = summarize(predicted)
        comparison.append({
            "rule": rule,
            "correct": sum(metric["correct"] for metric in condition_metrics.values()),
            "metrics": condition_metrics,
            "mrr": reciprocal_rank(predicted),
        })
    selected = max(comparison, key=lambda row: (row["correct"], row["mrr"]))
    selected_calibration = evidence.predict(scores, selected["rule"], classes)
    calibration_result = {
        "source": video_data["source"], "seed": SEED, "clips_per_class": per_class,
        "base_model": MODEL_ID, "base_revision": REVISION,
        "checkpoint": "weights/connector_lora.safetensors",
        "classes": classes, "prompts": prompts,
        "selection_metric": "total correct across all four conditions, then mean reciprocal rank, then rule order",
        "candidate_summary": comparison, "selected": selected, "rows": selected_calibration,
    }
    artifact_root = Path(artifact_root)
    write_json(artifact_root / "video_calibration.json", calibration_result)
    print("Выбранное правило:", selected, flush=True)
    selected_name = selected["rule"]["prompt"]
    target_evidence = VideoEvidence(experiment, model, {selected_name: prompts[selected_name]})
    target_scores = target_evidence.score_rows(root, targets)
    predictions = target_evidence.predict(target_scores, selected["rule"], classes)
    spec = prompts[selected_name]
    result = {
        "decoding": "calibrated-class-choice", "rule": selected["rule"],
        "metrics": summarize(predictions), "rows": predictions, "classes": classes,
        "question": spec["question"], "candidates": dict(enumerate(spec["answers"], 1)),
    }
    write_json(artifact_root / "video_results.json", result)
    print("Контрольные 12 роликов:", result["metrics"], flush=True)
    return calibration_result, result


def print_video_calibration(calibration):
    groups = Counter(row["class_name"] for row in calibration["rows"])
    print(f"Калибровка: {len(calibration['rows'])} роликов из train, по {calibration['clips_per_class']} на класс")
    print(dict(groups))
    print("Лучшие правила каждого формата на калибровке")
    for prompt in calibration["prompts"]:
        records = [row for row in calibration["candidate_summary"] if row["rule"]["prompt"] == prompt]
        winner = max(records, key=lambda row: (row["correct"], row["mrr"]))
        print(f"   {prompt:18} {winner['correct']}/{4 * len(calibration['rows'])} · {winner['rule']}")
    print("Выбранное правило:", calibration["selected"]["rule"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data_hw4"))
    parser.add_argument("--video-data", type=Path, default=Path("data_hw4_video"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--model-path")
    args = parser.parse_args()
    dataset = prepare_video_data(args.video_data)
    experiment = Experiment(args.data, args.model_path)
    model = experiment.load_delta("connector_lora", args.artifacts / "weights" / "connector_lora.safetensors")
    run_video_calibration(experiment, model, args.video_data, dataset, args.artifacts)


if __name__ == "__main__":
    main()
