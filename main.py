#!/usr/bin/env python
"""
VLM Detector Experiment Runner
------------------------------
✔ loops over attacks × models × datasets
✔ reproducible runs
✔ unified save directory structure
✔ supports scratch + saved modes
✔ easy ablation tables
"""

import matplotlib

matplotlib.use("Agg")  # headless backend

from datetime import datetime
from Constants import Datasets, Models, Attacks, Detectors
from Utils import release_memory, get_device, set_global_seed
from Experiment import run_experiment
import torch
import os

# =========================================================
# 🔧 Experiment Axes
# =========================================================

ATTACKS = Attacks.ALL

MODELS = [
    Models.VIT_B16,
    Models.VIT_B32,
    Models.CONVNEXT_BASE_W,
]

DATASETS = [
    Datasets.CIFAR_10,
    Datasets.STL_10,
    Datasets.TINY_IMAGENET,
]

DETECTORS = [
    Detectors.ENERGY_BASED,
    # Detectors.MSP
]

FORCE_ATTACK = True
FORCE_TRAIN = True
EVALUATE_TRANSFERABILITY = True

# =========================================================
# 🚀 Runner
# =========================================================


def prepare_experiment(
    attack_name: str,
    model_name: str,
    dataset_name: str,
    detector_name: str,
    device: torch.device,
):
    model_conf = Models.get_config(model_name=model_name)
    pretrained_weights = model_conf["pretrained"]

    dataset_conf = Datasets.get_config(dataset_name=dataset_name)
    batch_size = dataset_conf["batch_size"]
    base_dir = "../VisionLanguageDetection_Data"
    save_dir = os.path.join(
        base_dir, detector_name, attack_name, dataset_name, model_name
    )
    exp_name = f"{detector_name} | {dataset_name} | {model_name} | {attack_name}"
    adversarial_save_dir = os.path.join(
        base_dir, Detectors.ENERGY_BASED, attack_name, dataset_name, model_name
    )

    print("\n===================================================")
    print(f"🚀 Running experiment: {exp_name}")
    print(f"Attack   : {attack_name}")
    print(f"Model    : {model_name}")
    print(f"Dataset  : {dataset_name}")
    print(f"Save dir : {save_dir}")
    print("===================================================\n")

    # ✅ FIX: proper device detection

    start_time = datetime.now()
    run_experiment(
        save_dir=save_dir,
        adversarial_save_dir=adversarial_save_dir,
        dataset_name=dataset_name,
        batch_size=batch_size,
        attack_name=attack_name,
        model_name=model_name,
        pretrained_weights=pretrained_weights,
        detector_name=detector_name,
        device=device,
        force_attack=FORCE_ATTACK,
        force_train=FORCE_TRAIN,
        evaluate_transferability=EVALUATE_TRANSFERABILITY,  # ✅ NEW
    )

    print(f"\n✅ Finished {exp_name}")
    print(f"⏱ Duration: {datetime.now() - start_time}")
    print("---------------------------------------------------\n")


# =========================================================
# 🧪 Main loop
# =========================================================


def main():
    set_global_seed()
    print("\n🧠 VLM Detector Experiment Runner\n")
    device = get_device(show_device_info=True)

    for attack_name in ATTACKS:
        for model_name in MODELS:
            for dataset_name in DATASETS:
                for detector_name in DETECTORS:
                    prepare_experiment(
                        attack_name=attack_name,
                        model_name=model_name,
                        dataset_name=dataset_name,
                        detector_name=detector_name,
                        device=device,
                    )
                    release_memory()

    print("\n🎉 All experiments completed!")


if __name__ == "__main__":
    main()
